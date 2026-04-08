import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np
import warnings
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Dense, Dropout, Layer, MultiHeadAttention, 
                                     LayerNormalization, Conv1D, GlobalAveragePooling1D, 
                                     Add, Activation)
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')

# ── 1. Asymmetric Loss ────────────────────────────────────────────────────────
def asymmetric_mse(y_true, y_pred):
    """
    AMSE: Heavily penalizes over-predictions (safety conservatism).
    y_pred >= y_true -> Over-prediction (Alpha = 5.0)
    y_pred < y_true -> Under-prediction (Beta = 1.0)
    """
    diff = y_pred - y_true
    alpha = 5.0
    beta = 1.0
    loss = tf.where(diff >= 0, alpha * tf.square(diff), beta * tf.square(diff))
    return tf.reduce_mean(loss)

# ── 2. Localized Gradient Reversal Layer ─────────────────────────────────────
@tf.keras.utils.register_keras_serializable(package="Custom", name="GradientReversalLayer")
class GradientReversalLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.alpha = tf.Variable(0.0, trainable=False, dtype=tf.float32, name='grl_alpha')

    def call(self, x):
        @tf.custom_gradient
        def gradient_reverse(tensor):
            def grad(dy):
                return -dy * self.alpha
            return tf.identity(tensor), grad
        return gradient_reverse(x)

class GRLAnnealingCallback(tf.keras.callbacks.Callback):
    def __init__(self, grl_layer, total_epochs, gamma=10.0):
        super().__init__()
        self.grl_layer = grl_layer
        self.total_epochs = total_epochs
        self.gamma = gamma

    def on_epoch_end(self, epoch, logs=None):
        p = (epoch + 1) / self.total_epochs
        alpha = 2.0 / (1.0 + np.exp(-self.gamma * p)) - 1.0
        self.grl_layer.alpha.assign(float(alpha))
        print(f"  [GRL] Locally updated α = {alpha:.4f}")

# ── 3. Canonical Conformer Block ─────────────────────────────────────────────
class FeedForwardModule(Layer):
    def __init__(self, d_model, expansion_factor=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln = LayerNormalization()
        self.dense1 = Dense(d_model * expansion_factor, activation='swish')
        self.dropout1 = Dropout(dropout)
        self.dense2 = Dense(d_model)
        self.dropout2 = Dropout(dropout)

    def call(self, inputs):
        x = self.ln(inputs)
        x = self.dense1(x)
        x = self.dropout1(x)
        x = self.dense2(x)
        x = self.dropout2(x)
        return inputs + 0.5 * x

class MultiHeadSelfAttentionModule(Layer):
    def __init__(self, d_model, num_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln = LayerNormalization()
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.dropout = Dropout(dropout)

    def call(self, inputs):
        x = self.ln(inputs)
        x = self.mha(x, x)
        x = self.dropout(x)
        return inputs + x

class ConvolutionModule(Layer):
    def __init__(self, d_model, kernel_size=7, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln1 = LayerNormalization()
        self.pointwise1 = Conv1D(filters=2*d_model, kernel_size=1, padding='same')
        self.glu = Activation('sigmoid')
        self.depthwise = Conv1D(filters=d_model, kernel_size=kernel_size, padding='same', groups=d_model)
        self.ln2 = LayerNormalization()
        self.swish = Activation('swish')
        self.pointwise2 = Conv1D(filters=d_model, kernel_size=1, padding='same')
        self.dropout = Dropout(dropout)

    def call(self, inputs):
        x = self.ln1(inputs)
        x = self.pointwise1(x)
        x1, x2 = tf.split(x, 2, axis=-1)
        x = x1 * self.glu(x2)
        x = self.depthwise(x)
        x = self.ln2(x)
        x = self.swish(x)
        x = self.pointwise2(x)
        x = self.dropout(x)
        return inputs + x

def build_conformer_dann(input_shape, d_model=32, num_heads=4):
    feature_input = Input(shape=input_shape, name="features")
    
    x = Dense(d_model)(feature_input)
    
    x = FeedForwardModule(d_model)(x)
    x = MultiHeadSelfAttentionModule(d_model, num_heads)(x)
    x = ConvolutionModule(d_model, kernel_size=7)(x)
    x = FeedForwardModule(d_model)(x)
    x = LayerNormalization()(x)
    
    features = GlobalAveragePooling1D()(x)
    
    # Task Predictor
    y = Dense(32, activation='swish')(features)
    y = Dropout(0.2)(y)
    rul_output = Dense(1, activation='linear', name="rul_output")(y)
    
    # Domain Classifier
    grl = GradientReversalLayer(name="grl")(features)
    d = Dense(16, activation='swish')(grl)
    domain_output = Dense(1, activation='sigmoid', name="domain_output")(d)
    
    model = Model(inputs=feature_input, outputs={"rul_output": rul_output, "domain_output": domain_output})
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss={'rul_output': asymmetric_mse, 'domain_output': 'binary_crossentropy'},
        loss_weights={'rul_output': 1.0, 'domain_output': 0.1}
    )
    return model

# ── 4. Data Processing ────────────────────────────────────────────────────────

# New physical baseline for Asset 103481 (Derived from real sensors + ISO 10816)
HEALTHY_BASELINE_RMS = 1.5   # mm/s (Real-world mean)
FAILURE_THRESHOLD_RMS = 11.2 # mm/s (ISO Danger Zone)

def piecewise_rul(ruls, t_crit=500.0, max_rul=2244.0):
    updated_ruls = []
    for r in ruls:
        elapsed = max_rul - r
        if elapsed < t_crit:
            updated_ruls.append(max_rul)
        else:
            updated_ruls.append(r)
    return np.array(updated_ruls)

def create_sequences_grouped(df, feature_cols, seq_length=24, is_synth=False):
    X, y, groups = [], [], []
    group_col = 'cycle_id' if is_synth else 'assetId'
    
    if group_col not in df.columns:
        df[group_col] = 1 
        
    for asset_id, group in df.groupby(group_col):
        sort_col = 'hours_elapsed' if is_synth else 'timestamp'
        if sort_col in group.columns:
            group = group.sort_values(sort_col).reset_index(drop=True)
            
        vals = group[feature_cols].values
        ruls = group['RUL'].values if 'RUL' in group.columns else np.zeros(len(group))
        
        if is_synth:
            ruls = piecewise_rul(ruls, t_crit=500.0, max_rul=ruls.max() if len(ruls)>0 else 2244.0)

        for i in range(len(vals) - seq_length):
            X.append(vals[i : i + seq_length])
            y.append(ruls[i + seq_length - 1]) 
            groups.append(asset_id)

    return np.array(X), np.array(y), np.array(groups)

def augment_real_data(X_real, augmentation_factor=2):
    X_aug = []
    for base_seq in X_real:
        X_aug.append(base_seq)
        for _ in range(augmentation_factor):
            scale = np.random.uniform(0.85, 1.15)
            noise = np.random.normal(0, 0.05, size=base_seq.shape)
            # Expanded clip to accommodate the robust scaling factor mapping
            aug_seq = np.clip((base_seq * scale) + noise, 0.0, 15.0) 
            X_aug.append(aug_seq)
    return np.array(X_aug)

def main():
    print("==========================================================================")
    print("🚀 PINN-CONFORMER TRANSFER LEARNING (UDA)")
    print("   Canonical Conformer Block | Piecewise RUL | Asymmetric Loss | Physics Scaling")
    print("==========================================================================")

    synth_csv = "Synthetic_RunToFailure_Dataset.csv"
    if not os.path.exists(synth_csv):
        print(f"❌ {synth_csv} not found. Please regenerate with twin_synthetic_generator.py first.")
        return

    df_synth = pd.read_csv(synth_csv)
    
    # ==========================================
    # FIX: UNIFIED RATIO-BASED NORMALIZATION (mm/s)
    # Norm = RMS_actual / HEALTHY_BASELINE (Centered at 1.0)
    # ==========================================
    if 'sim_rms_y' in df_synth.columns:
        df_synth['sim_rms_norm'] = df_synth['sim_rms_y'] / HEALTHY_BASELINE_RMS
        df_synth['sim_rms_norm'] = df_synth['sim_rms_norm'].clip(lower=0.0, upper=15.0)

    feature_cols = ['sim_rms_norm']
    SEQ_LEN = 24

    X_train_sim, y_train_sim, groups_sim = create_sequences_grouped(df_synth, feature_cols, SEQ_LEN, is_synth=True)
    print(f"--> Synthetic Source: {len(X_train_sim)} sequences | RUL range [{y_train_sim.min():.0f}, {y_train_sim.max():.0f}] h")

    model = build_conformer_dann(input_shape=(SEQ_LEN, len(feature_cols)))

    # Phase 1: Pre-training
    print("\n[1/2] Pre-Training Conformer on Synthetic Domain...")
    gkf = GroupKFold(n_splits=5)
    train_idx, val_idx = next(gkf.split(X_train_sim, y_train_sim, groups=groups_sim))
    X_t, y_t = X_train_sim[train_idx], y_train_sim[train_idx]
    X_v, y_v = X_train_sim[val_idx],   y_train_sim[val_idx]

    d_t = np.zeros((len(X_t), 1))
    d_v = np.zeros((len(X_v), 1))

    grl_layer = model.get_layer("grl")
    anneal_cb_pre = GRLAnnealingCallback(grl_layer=grl_layer, total_epochs=15, gamma=10.0)

    model.fit(
        X_t, {"rul_output": y_t, "domain_output": d_t},
        validation_data=(X_v, {"rul_output": y_v, "domain_output": d_v}),
        epochs=15,
        batch_size=64,
        callbacks=[anneal_cb_pre],
        verbose=1
    )

    # Phase 2: Adaptation
    print("\n[2/2] Adversarial Fine-Tuning with Unfiltered Real Target Domain...")

    real_csv = os.path.join('powerbi_data', 'ML_Master_Dataset.csv')
    if os.path.exists(real_csv):
        df_real = pd.read_csv(real_csv)
        
        rms_col = next((c for c in ['Vibration RMS Radial', 'Vibration Accel. P2P Radial', 'Vibration RMS Axial'] if c in df_real.columns), None)
        rpm_col = next((c for c in ['FFT_speed', 'Motor Speed', 'Motor RPM', 'Rotational Speed'] if c in df_real.columns), None)
        pow_col = next((c for c in ['Output Power', 'Motor Power', 'EnergyConsumption'] if c in df_real.columns), None)
        
        if rms_col and rpm_col and pow_col:
            # ==========================================
            # FIX: 450 kW Industrial scaling configuration
            # ==========================================
            V_nominal = df_real[rms_col].quantile(0.10)
            w_nominal = 296.8125 # True gearbox output RPM
            P_nominal = 450.0    # Updated to 450 kW class
            
            V_nominal = max(V_nominal, 0.1) if not np.isnan(V_nominal) else 1.0
            P_nominal = max(P_nominal, 1.0)
            
            # IS_IDLE Masking
            mask_idle = (df_real[rpm_col] < 10) | (df_real[pow_col] < 5)
            df_real.loc[mask_idle, rms_col] = np.nan
            df_real[rms_col] = df_real[rms_col].ffill().fillna(V_nominal)
            df_real.loc[mask_idle, rpm_col] = w_nominal 
            df_real.loc[mask_idle, pow_col] = P_nominal
            
            w_series = df_real[rpm_col]
            P_series = df_real[pow_col]

            # Quadratic Scaling: V_norm = V / ((P/P_nom) * (w_series/w_nom)^2)
            dynamic_baseline = V_nominal * (P_series / P_nominal) * ((w_series / w_nominal)**2)
            dynamic_baseline = dynamic_baseline.clip(lower=0.1)
            
            # This centers real healthy data at ~1.0, matching the synthetic scaling
            df_real['sim_rms_norm'] = (df_real[rms_col] / dynamic_baseline).fillna(1.0)
            print(f"--> Applied strict kinematic quadratic scaling for 450kW, mapping to {HEALTHY_BASELINE_RMS} mm/s baseline.")
        else:
            df_real['sim_rms_norm'] = 1.0
            print("⚠ Missing columns, applying fallback static value.")

        X_real, _, _ = create_sequences_grouped(df_real, ['sim_rms_norm'], SEQ_LEN, is_synth=False)

        if len(X_real) > 0:
            X_aug = augment_real_data(X_real, augmentation_factor=2)
            
            X_combined = np.concatenate([X_aug, X_t], axis=0) 
            y_mixed_rul = np.concatenate([np.zeros(len(X_aug)), y_t], axis=0)
            d_mixed = np.concatenate([np.ones((len(X_aug), 1)), np.zeros((len(X_t), 1))], axis=0)
            
            sample_w_rul = np.concatenate([np.zeros(len(X_aug)), np.ones(len(X_t))], axis=0)
            sample_w_dom = np.ones(len(X_combined))
            
            idx = np.random.permutation(len(X_combined))
            
            X_real_val_split = X_real[:int(len(X_real)*0.2)]
            X_combined_val = np.concatenate([X_real_val_split, X_v], axis=0)
            y_mixed_val_rul = np.concatenate([np.zeros(len(X_real_val_split)), y_v], axis=0)
            d_mixed_val = np.concatenate([np.ones((len(X_real_val_split), 1)), np.zeros((len(X_v), 1))], axis=0)
            sample_w_val_rul = np.concatenate([np.zeros(len(X_real_val_split)), np.ones(len(X_v))], axis=0)
            sample_w_val_dom = np.ones(len(X_combined_val))

            anneal_cb_ft = GRLAnnealingCallback(grl_layer=grl_layer, total_epochs=10, gamma=10.0)

            model.compile(
                optimizer=Adam(learning_rate=5e-5),
                loss={'rul_output': asymmetric_mse, 'domain_output': 'binary_crossentropy'},
                loss_weights={'rul_output': 1.0, 'domain_output': 1.0}
            )

            print(f"--> Mix Train: {len(X_aug)} Real Aug + {len(X_t)} Synth = {len(X_combined)}")
            
            model.fit(
                X_combined[idx],
                {"rul_output": y_mixed_rul[idx], "domain_output": d_mixed[idx]},
                sample_weight={"rul_output": sample_w_rul[idx], "domain_output": sample_w_dom[idx]},
                validation_data=(
                    X_combined_val, 
                    {"rul_output": y_mixed_val_rul, "domain_output": d_mixed_val},
                    {"rul_output": sample_w_val_rul, "domain_output": sample_w_val_dom}
                ),
                epochs=10,
                batch_size=64,
                callbacks=[anneal_cb_ft],
                verbose=1
            )
        else:
             print("⚠ Insufficient data for Phase 2.")

    out_model_file = 'digital_twin_conformer.weights.h5'
    model.save_weights(out_model_file)
    print(f"\n🧠✅ PINN-CONFORMER UDA COMPLETED → '{out_model_file}'")

if __name__ == "__main__":
    main()

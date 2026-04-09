import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import json
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Layer, MultiHeadAttention,
    LayerNormalization, Conv1D, GlobalAveragePooling1D, Embedding
)
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

# ============================================================
# 0. REPRODUCIBILITY
# ============================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================
# 1. FEATURE CONTRACT (SHARED SYNTH ↔ REAL)
# ============================================================
FEATURE_COLS = [
    "rms_radial_norm",
    "acc_rms_radial_norm",
    "p2p_radial_norm",
    "rpm_norm",
    "power_norm",
]

SEQ_LEN = 24

# ------------------------------------------------------------
# Reference values (must match synthetic generator references)
# Prefer replacing these with healthy-baseline estimates from
# a larger real historical set if available.
# ------------------------------------------------------------
RMS_REF_RADIAL_MM_S = 0.726
ACC_REF_RADIAL_G = 0.4675
P2P_REF_RADIAL_G = 2.8574
RPM_REF = 1530.0
POWER_REF_KW = 253.63

# Clip ranges for normalized features
FEATURE_CLIP_RANGES = {
    "rms_radial_norm": (0.0, 20.0),
    "acc_rms_radial_norm": (0.0, 20.0),
    "p2p_radial_norm": (0.0, 20.0),
    "rpm_norm": (0.5, 1.5),
    "power_norm": (0.0, 2.0),
}

# ============================================================
# 2. LOSS FUNCTION
# ============================================================
def asymmetric_mse(y_true, y_pred):
    """
    Penalize over-predictions more strongly for conservative RUL behavior.
    """
    diff = y_pred - y_true
    alpha = 5.0   # over-prediction penalty
    beta = 1.0    # under-prediction penalty
    loss = tf.where(diff >= 0, alpha * tf.square(diff), beta * tf.square(diff))
    return tf.reduce_mean(loss)

# ============================================================
# 3. GRADIENT REVERSAL LAYER
# ============================================================
@tf.keras.utils.register_keras_serializable(package="Custom", name="GradientReversalLayer")
class GradientReversalLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.alpha = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="grl_alpha")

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
        p = (epoch + 1) / max(self.total_epochs, 1)
        alpha = 2.0 / (1.0 + np.exp(-self.gamma * p)) - 1.0
        self.grl_layer.alpha.assign(float(alpha))
        print(f"  [GRL] Updated α = {alpha:.4f}")

# ============================================================
# 4. POSITIONAL ENCODING
# ============================================================
class TrainablePositionalEncoding(Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        self.pos_embedding = Embedding(input_dim=seq_len, output_dim=d_model)

    def call(self, x):
        positions = tf.range(start=0, limit=self.seq_len, delta=1)
        pos_embed = self.pos_embedding(positions)   # (seq_len, d_model)
        pos_embed = tf.expand_dims(pos_embed, axis=0)  # (1, seq_len, d_model)
        return x + pos_embed

# ============================================================
# 5. CONFORMER BLOCKS
# ============================================================
class FeedForwardModule(Layer):
    def __init__(self, d_model, expansion_factor=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln = LayerNormalization()
        self.dense1 = Dense(d_model * expansion_factor, activation="swish")
        self.dropout1 = Dropout(dropout)
        self.dense2 = Dense(d_model)
        self.dropout2 = Dropout(dropout)

    def call(self, inputs, training=None):
        x = self.ln(inputs)
        x = self.dense1(x)
        x = self.dropout1(x, training=training)
        x = self.dense2(x)
        x = self.dropout2(x, training=training)
        return inputs + 0.5 * x

class MultiHeadSelfAttentionModule(Layer):
    def __init__(self, d_model, num_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.ln = LayerNormalization()
        self.mha = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout
        )
        self.dropout = Dropout(dropout)

    def call(self, inputs, training=None):
        x = self.ln(inputs)
        x = self.mha(x, x, training=training)
        x = self.dropout(x, training=training)
        return inputs + x

class ConvolutionModule(Layer):
    def __init__(self, d_model, kernel_size=7, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.ln1 = LayerNormalization()
        self.pointwise1 = Conv1D(filters=2 * d_model, kernel_size=1, padding="same")
        self.depthwise = Conv1D(
            filters=d_model,
            kernel_size=kernel_size,
            padding="same",
            groups=d_model
        )
        self.ln2 = LayerNormalization()
        self.pointwise2 = Conv1D(filters=d_model, kernel_size=1, padding="same")
        self.dropout = Dropout(dropout)

    def call(self, inputs, training=None):
        x = self.ln1(inputs)
        x = self.pointwise1(x)

        # GLU
        x1, x2 = tf.split(x, 2, axis=-1)
        x = x1 * tf.sigmoid(x2)

        x = self.depthwise(x)
        x = self.ln2(x)
        x = tf.nn.swish(x)
        x = self.pointwise2(x)
        x = self.dropout(x, training=training)
        return inputs + x

def build_conformer_dann(seq_len, num_features, d_model=32, num_heads=4, dropout=0.1):
    feature_input = Input(shape=(seq_len, num_features), name="features")

    x = Dense(d_model, name="input_projection")(feature_input)
    x = TrainablePositionalEncoding(seq_len=seq_len, d_model=d_model, name="pos_encoding")(x)

    x = FeedForwardModule(d_model, dropout=dropout, name="ffm_1")(x)
    x = MultiHeadSelfAttentionModule(d_model, num_heads, dropout=dropout, name="mhsa")(x)
    x = ConvolutionModule(d_model, kernel_size=7, dropout=dropout, name="conv_mod")(x)
    x = FeedForwardModule(d_model, dropout=dropout, name="ffm_2")(x)
    x = LayerNormalization(name="encoder_ln")(x)

    features = GlobalAveragePooling1D(name="global_pool")(x)

    # RUL head
    y = Dense(32, activation="swish", name="rul_dense")(features)
    y = Dropout(0.2, name="rul_dropout")(y)
    rul_output = Dense(1, activation="linear", name="rul_output")(y)

    # Domain head
    grl = GradientReversalLayer(name="grl")(features)
    d = Dense(16, activation="swish", name="domain_dense")(grl)
    d = Dropout(0.1, name="domain_dropout")(d)
    domain_output = Dense(1, activation="sigmoid", name="domain_output")(d)

    model = Model(
        inputs=feature_input,
        outputs={"rul_output": rul_output, "domain_output": domain_output}
    )
    return model

# ============================================================
# 6. DATA HELPERS
# ============================================================
def piecewise_rul(ruls, t_crit=500.0, max_rul=None):
    """
    Flat early-life RUL plateau, then normal decline.
    """
    if len(ruls) == 0:
        return np.array([])

    if max_rul is None:
        max_rul = float(np.max(ruls))

    updated_ruls = []
    for r in ruls:
        elapsed = max_rul - r
        if elapsed < t_crit:
            updated_ruls.append(max_rul)
        else:
            updated_ruls.append(r)
    return np.array(updated_ruls, dtype=float)

def clip_feature_columns(df, feature_cols):
    df = df.copy()
    for c in feature_cols:
        lo, hi = FEATURE_CLIP_RANGES.get(c, (-np.inf, np.inf))
        df[c] = df[c].clip(lower=lo, upper=hi)
    return df

def create_sequences_grouped(df, feature_cols, seq_length=24, is_synth=False):
    X, y, groups = [], [], []
    group_col = "cycle_id" if is_synth else "assetId"

    df = df.copy()
    if group_col not in df.columns:
        df[group_col] = 1

    sort_col = "hours_elapsed" if is_synth else "timestamp"

    for asset_id, group in df.groupby(group_col):
        if sort_col in group.columns:
            group = group.sort_values(sort_col).reset_index(drop=True)
        else:
            group = group.reset_index(drop=True)

        vals = group[feature_cols].values.astype(np.float32)
        ruls = group["RUL"].values.astype(np.float32) if "RUL" in group.columns else np.zeros(len(group), dtype=np.float32)

        if is_synth:
            ruls = piecewise_rul(ruls, t_crit=500.0, max_rul=ruls.max() if len(ruls) > 0 else 2244.0)

        if len(vals) < seq_length:
            continue

        # FIXED OFF-BY-ONE
        for i in range(len(vals) - seq_length + 1):
            X.append(vals[i:i + seq_length])
            y.append(ruls[i + seq_length - 1])
            groups.append(asset_id)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(groups)

def find_first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def augment_real_data(X_real, augmentation_factor=2):
    """
    Mild feature-wise augmentation for unlabeled target domain.
    Assumes normalized inputs centered roughly around 1.0.
    """
    X_aug = []
    for base_seq in X_real:
        X_aug.append(base_seq)

        for _ in range(augmentation_factor):
            aug = base_seq.copy()

            # Feature-wise perturbation
            # [rms, acc_rms, p2p, rpm, power]
            scales = np.array([
                np.random.uniform(0.90, 1.10),  # rms
                np.random.uniform(0.92, 1.08),  # acc_rms
                np.random.uniform(0.90, 1.10),  # p2p
                np.random.uniform(0.98, 1.02),  # rpm
                np.random.uniform(0.95, 1.05),  # power
            ], dtype=np.float32)

            noise = np.random.normal(0.0, 0.02, size=aug.shape).astype(np.float32)
            aug = aug * scales.reshape(1, -1) + noise

            # clip each feature to valid range
            for j, c in enumerate(FEATURE_COLS):
                lo, hi = FEATURE_CLIP_RANGES[c]
                aug[:, j] = np.clip(aug[:, j], lo, hi)

            X_aug.append(aug)

    return np.array(X_aug, dtype=np.float32)

def prepare_synthetic_dataframe(df_synth):
    df = df_synth.copy()

    required = ["cycle_id", "hours_elapsed", "RUL"] + FEATURE_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Synthetic dataset missing required columns: {missing}\n"
            f"Expected at least: {required}"
        )

    df = clip_feature_columns(df, FEATURE_COLS)
    return df

def prepare_real_dataframe(df_real):
    """
    Builds the same shared normalized feature columns used by synthetic data.

    Expected real column mapping (Spanish/English aliases):
      - Vibración (radial) / Vibration RMS Radial
      - Acceleration RMS (Radial)
      - Peak to Peak (Radial)
      - Velocidad / Motor RPM / Rotational Speed
      - Potencia de salida / Output Power
    """
    df = df_real.copy()

    # -------- Grouping / sorting --------
    asset_col = find_first_existing_column(df, ["assetId", "asset_id", "AssetId", "asset"])
    if asset_col is None:
        df["assetId"] = 1
    elif asset_col != "assetId":
        df["assetId"] = df[asset_col]

    ts_col = find_first_existing_column(df, ["timestamp", "Timestamp", "date", "Date", "datetime"])
    if ts_col is not None and ts_col != "timestamp":
        df["timestamp"] = df[ts_col]

    # -------- Real feature columns --------
    radial_rms_col = find_first_existing_column(df, [
        "Vibración (radial)",
        "Vibration RMS Radial",
        "Vibration Radial RMS",
        "Vibracion radial",
    ])

    acc_rms_rad_col = find_first_existing_column(df, [
        "Acceleration RMS (Radial)",
        "Acceleration RMS Radial",
        "Accel RMS Radial",
    ])

    p2p_rad_col = find_first_existing_column(df, [
        "Peak to Peak (Radial)",
        "Peak to Peak Radial",
        "Vibration Accel. P2P Radial",
        "P2P Radial",
    ])

    rpm_col = find_first_existing_column(df, [
        "Velocidad",
        "Motor RPM",
        "Motor Speed",
        "Rotational Speed",
        "FFT_speed",
        "RPM",
    ])

    power_col = find_first_existing_column(df, [
        "Potencia de salida",
        "Output Power",
        "Motor Power",
        "EnergyConsumption",
        "Power",
    ])

    # -------- Missing column handling --------
    missing_msgs = []
    if radial_rms_col is None:
        missing_msgs.append("Vibración (radial)")
    if acc_rms_rad_col is None:
        missing_msgs.append("Acceleration RMS (Radial)")
    if p2p_rad_col is None:
        missing_msgs.append("Peak to Peak (Radial)")
    if rpm_col is None:
        missing_msgs.append("Velocidad / RPM")
    if power_col is None:
        missing_msgs.append("Potencia de salida / Power")

    if missing_msgs:
        print(f"⚠ Missing real columns: {missing_msgs}")
        print("   Missing features will be filled with neutral value 1.0 after normalization.")

    # -------- Raw numeric conversion --------
    def numeric_or_nan(col):
        if col is None:
            return pd.Series(np.nan, index=df.index)
        return pd.to_numeric(df[col], errors="coerce")

    radial_rms = numeric_or_nan(radial_rms_col)
    acc_rms_rad = numeric_or_nan(acc_rms_rad_col)
    p2p_rad = numeric_or_nan(p2p_rad_col)
    rpm = numeric_or_nan(rpm_col)
    power = numeric_or_nan(power_col)

    # -------- Idle masking --------
    idle_mask = (rpm.fillna(0) < 10) | (power.fillna(0) < 5)

    radial_rms = radial_rms.mask(idle_mask)
    acc_rms_rad = acc_rms_rad.mask(idle_mask)
    p2p_rad = p2p_rad.mask(idle_mask)

    # -------- Fill missing with baseline references --------
    radial_rms = radial_rms.ffill().fillna(RMS_REF_RADIAL_MM_S)
    acc_rms_rad = acc_rms_rad.ffill().fillna(ACC_REF_RADIAL_G)
    p2p_rad = p2p_rad.ffill().fillna(P2P_REF_RADIAL_G)
    rpm = rpm.ffill().fillna(RPM_REF)
    power = power.ffill().fillna(POWER_REF_KW)

    # -------- Build normalized shared features --------
    df["rms_radial_norm"] = radial_rms / max(RMS_REF_RADIAL_MM_S, 1e-6)
    df["acc_rms_radial_norm"] = acc_rms_rad / max(ACC_REF_RADIAL_G, 1e-6)
    df["p2p_radial_norm"] = p2p_rad / max(P2P_REF_RADIAL_G, 1e-6)
    df["rpm_norm"] = rpm / max(RPM_REF, 1e-6)
    df["power_norm"] = power / max(POWER_REF_KW, 1e-6)

    df = clip_feature_columns(df, FEATURE_COLS)
    return df

def grouped_holdout(X, groups, val_fraction=0.2):
    """
    Simple grouped holdout for real target domain validation.
    """
    if len(X) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    unique_groups = np.unique(groups)
    if len(unique_groups) <= 1:
        n_val = max(1, int(len(X) * val_fraction))
        idx = np.arange(len(X))
        return idx[n_val:], idx[:n_val]

    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_groups)

    n_val_groups = max(1, int(len(unique_groups) * val_fraction))
    val_groups = set(unique_groups[:n_val_groups])

    train_idx = np.array([i for i, g in enumerate(groups) if g not in val_groups], dtype=int)
    val_idx = np.array([i for i, g in enumerate(groups) if g in val_groups], dtype=int)

    if len(val_idx) == 0:
        n_val = max(1, int(len(X) * val_fraction))
        idx = np.arange(len(X))
        return idx[n_val:], idx[:n_val]

    return train_idx, val_idx

# ============================================================
# 7. TRAINING
# ============================================================
def main():
    print("==========================================================================")
    print("🚀 PHYSICS-ALIGNED CONFORMER + UDA")
    print("   Shared Features: Radial RMS | Radial Acc RMS | Radial P2P | RPM | Power")
    print("==========================================================================")

    synth_csv = "Synthetic_RunToFailure_Dataset.csv"
    if not os.path.exists(synth_csv):
        print(f"❌ {synth_csv} not found. Regenerate it first with the updated synthetic generator.")
        return

    df_synth = pd.read_csv(synth_csv)
    df_synth = prepare_synthetic_dataframe(df_synth)

    X_train_sim, y_train_sim, groups_sim = create_sequences_grouped(
        df_synth,
        FEATURE_COLS,
        seq_length=SEQ_LEN,
        is_synth=True
    )

    if len(X_train_sim) == 0:
        raise RuntimeError("No synthetic training sequences were created. Check dataset length and SEQ_LEN.")

    print(f"--> Synthetic Source: {len(X_train_sim)} sequences | "
          f"RUL range [{y_train_sim.min():.0f}, {y_train_sim.max():.0f}] h")

    model = build_conformer_dann(
        seq_len=SEQ_LEN,
        num_features=len(FEATURE_COLS),
        d_model=32,
        num_heads=4,
        dropout=0.1
    )

    # --------------------------------------------------------
    # Phase 1: Source-only supervised pretraining
    # --------------------------------------------------------
    print("\n[1/2] Source-Only Pretraining on Synthetic Domain...")

    gkf = GroupKFold(n_splits=min(5, max(2, len(np.unique(groups_sim)))))
    train_idx, val_idx = next(gkf.split(X_train_sim, y_train_sim, groups=groups_sim))

    X_t, y_t = X_train_sim[train_idx], y_train_sim[train_idx]
    X_v, y_v = X_train_sim[val_idx], y_train_sim[val_idx]

    # Domain labels still required by model output signature, but domain loss disabled
    d_t = np.zeros((len(X_t), 1), dtype=np.float32)
    d_v = np.zeros((len(X_v), 1), dtype=np.float32)

    grl_layer = model.get_layer("grl")
    grl_layer.alpha.assign(0.0)

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss={"rul_output": asymmetric_mse, "domain_output": "binary_crossentropy"},
        loss_weights={"rul_output": 1.0, "domain_output": 0.0},
    )

    model.fit(
        X_t,
        {"rul_output": y_t, "domain_output": d_t},
        validation_data=(X_v, {"rul_output": y_v, "domain_output": d_v}),
        epochs=15,
        batch_size=64,
        verbose=1
    )

    # --------------------------------------------------------
    # Phase 2: Domain adaptation with real target data
    # --------------------------------------------------------
    print("\n[2/2] Adversarial Fine-Tuning with Real Target Domain...")

    real_csv = os.path.join("powerbi_data", "ML_Master_Dataset.csv")
    if not os.path.exists(real_csv):
        print(f"⚠ Real dataset not found at '{real_csv}'. Skipping adaptation phase.")
    else:
        df_real = pd.read_csv(real_csv)
        df_real = prepare_real_dataframe(df_real)

        X_real, _, groups_real = create_sequences_grouped(
            df_real,
            FEATURE_COLS,
            seq_length=SEQ_LEN,
            is_synth=False
        )

        if len(X_real) == 0:
            print("⚠ No real sequences available for adaptation. Skipping Phase 2.")
        else:
            print(f"--> Real Target: {len(X_real)} unlabeled sequences")

            real_train_idx, real_val_idx = grouped_holdout(X_real, groups_real, val_fraction=0.2)
            X_real_train = X_real[real_train_idx]
            X_real_val = X_real[real_val_idx]

            X_aug = augment_real_data(X_real_train, augmentation_factor=2)

            # Mixed training set:
            # - real target sequences: domain=1, no RUL supervision
            # - synthetic sequences:   domain=0, with RUL supervision
            X_combined = np.concatenate([X_aug, X_t], axis=0)

            y_mixed_rul = np.concatenate([
                np.zeros(len(X_aug), dtype=np.float32),   # ignored by sample weights
                y_t.astype(np.float32)
            ], axis=0)

            d_mixed = np.concatenate([
                np.ones((len(X_aug), 1), dtype=np.float32),    # real domain = 1
                np.zeros((len(X_t), 1), dtype=np.float32)      # synthetic domain = 0
            ], axis=0)

            sample_w_rul = np.concatenate([
                np.zeros(len(X_aug), dtype=np.float32),        # no real RUL labels
                np.ones(len(X_t), dtype=np.float32)
            ], axis=0)

            sample_w_dom = np.ones(len(X_combined), dtype=np.float32)

            # Validation mix
            X_combined_val = np.concatenate([X_real_val, X_v], axis=0)

            y_mixed_val_rul = np.concatenate([
                np.zeros(len(X_real_val), dtype=np.float32),   # ignored
                y_v.astype(np.float32)
            ], axis=0)

            d_mixed_val = np.concatenate([
                np.ones((len(X_real_val), 1), dtype=np.float32),
                np.zeros((len(X_v), 1), dtype=np.float32)
            ], axis=0)

            sample_w_val_rul = np.concatenate([
                np.zeros(len(X_real_val), dtype=np.float32),
                np.ones(len(X_v), dtype=np.float32)
            ], axis=0)

            sample_w_val_dom = np.ones(len(X_combined_val), dtype=np.float32)

            # Shuffle combined train set
            idx = np.random.permutation(len(X_combined))

            # Enable GRL for adaptation
            anneal_cb_ft = GRLAnnealingCallback(
                grl_layer=grl_layer,
                total_epochs=10,
                gamma=10.0
            )

            model.compile(
                optimizer=Adam(learning_rate=5e-5),
                loss={"rul_output": asymmetric_mse, "domain_output": "binary_crossentropy"},
                loss_weights={"rul_output": 1.0, "domain_output": 1.0},
            )

            print(f"--> Mixed Train: {len(X_aug)} Real Aug + {len(X_t)} Synth = {len(X_combined)}")
            print(f"--> Mixed Val:   {len(X_real_val)} Real + {len(X_v)} Synth = {len(X_combined_val)}")

            model.fit(
                X_combined[idx],
                {
                    "rul_output": y_mixed_rul[idx],
                    "domain_output": d_mixed[idx],
                },
                sample_weight={
                    "rul_output": sample_w_rul[idx],
                    "domain_output": sample_w_dom[idx],
                },
                validation_data=(
                    X_combined_val,
                    {
                        "rul_output": y_mixed_val_rul,
                        "domain_output": d_mixed_val,
                    },
                    {
                        "rul_output": sample_w_val_rul,
                        "domain_output": sample_w_val_dom,
                    },
                ),
                epochs=10,
                batch_size=64,
                callbacks=[anneal_cb_ft],
                verbose=1
            )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------
    out_model_file = "digital_twin_conformer.weights.h5"
    model.save_weights(out_model_file)

    metadata = {
        "feature_cols": FEATURE_COLS,
        "seq_len": SEQ_LEN,
        "references": {
            "rms_ref_radial_mm_s": RMS_REF_RADIAL_MM_S,
            "acc_ref_radial_g": ACC_REF_RADIAL_G,
            "p2p_ref_radial_g": P2P_REF_RADIAL_G,
            "rpm_ref": RPM_REF,
            "power_ref_kw": POWER_REF_KW,
        },
        "seed": SEED,
        "model_type": "conformer_dann",
        "source_pretraining": True,
        "domain_adaptation": True,
    }

    with open("digital_twin_conformer_config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"\n🧠✅ PHYSICS-ALIGNED CONFORMER UDA COMPLETED → '{out_model_file}'")
    print("📝 Saved config → 'digital_twin_conformer_config.json'")


if __name__ == "__main__":
    main()
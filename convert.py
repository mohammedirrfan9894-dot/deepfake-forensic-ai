import os
import shutil
import numpy as np
import tensorflow as tf

MODEL_PATH = "deepfake_efficientnet.keras"
OUTPUT_PATH = "deepfake_model.tflite"
SAVED_MODEL_DIR = "tmp_saved_model"

old_model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Rebuild graph skipping RandomFlip / augmentation layers
x = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32)
y = x
for layer in old_model.layers:
    name = layer.name.lower()
    if any(k in name for k in ["input", "random", "flip", "rotation", "zoom", "contrast", "translation"]):
        continue
    y = layer(y, training=False) if isinstance(layer, tf.keras.Model) else layer(y)

clean_model = tf.keras.Model(inputs=x, outputs=y)

# Export as SavedModel first so all variables are frozen into constants
if os.path.exists(SAVED_MODEL_DIR):
    shutil.rmtree(SAVED_MODEL_DIR)
clean_model.export(SAVED_MODEL_DIR)

# Convert from SavedModel (no READ_VARIABLE / SELECT_TF_OPS)
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

tflite_model = converter.convert()

# Clean up temp folder
shutil.rmtree(SAVED_MODEL_DIR)

with open(OUTPUT_PATH, "wb") as f:
    f.write(tflite_model)
print(f"SUCCESS! Saved {OUTPUT_PATH} ({len(tflite_model) / 1e6:.1f} MB)")

# Verify outputs match between old_model and TFLite
interpreter = tf.lite.Interpreter(model_path=OUTPUT_PATH)
interpreter.allocate_tensors()
input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]

rng = np.random.default_rng(0)
max_diff = 0.0
for _ in range(5):
    sample = rng.uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
    keras_out = old_model(sample, training=False).numpy()
    interpreter.set_tensor(input_index, sample)
    interpreter.invoke()
    tflite_out = interpreter.get_tensor(output_index)
    max_diff = max(max_diff, float(np.abs(keras_out - tflite_out).max()))

print(f"Max output difference: {max_diff:.4f}")
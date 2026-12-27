import tensorflow as tf

model = tf.keras.models.load_model("deepfake_efficientnet.keras")

# Export as SavedModel first, then convert (most reliable in TF 2.18)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS,
]
converter._experimental_lower_tensor_list_ops = False

tflite_model = converter.convert()

with open("deepfake_model.tflite", "wb") as f:
    f.write(tflite_model)

print("SUCCESS! Created deepfake_model.tflite")
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os
from tensorflow.keras.preprocessing import image


# === Load Dataset ===
dataset_path = 'dataset'  # folder with subfolders: fire/, no_fire/
img_size = (64, 64)
batch_size = 4

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    image_size=img_size,
    batch_size=batch_size
)

# Normalize pixel values (0–1)
normalization_layer = tf.keras.layers.experimental.preprocessing.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

# === Build the CNN Model ===
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

# Compile and Train
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])


# === Train Model ===
model.fit(train_ds, epochs=10)
model.save('firedetection_model.keras')
print(" :) Model trained and saved!")

# === Load and Predict on Test Image ===
img_path = 'fire_test2.png'  # this to your testing image
if not os.path.exists(img_path):
    raise FileNotFoundError(f" :( Test image not found: {img_path}")

# Preprocess image
test_img = image.load_img(img_path, target_size=img_size)
img_array = image.img_to_array(test_img)
img_array = np.expand_dims(img_array, axis=0)  # shape (1, 64, 64, 3)
img_array /= 255.0  # normalize

# Load model and predict
mymodel = tf.keras.models.load_model('firedetection_model.keras')
prediction = mymodel.predict(img_array)

# === Show Prediction Result ===
if prediction[0][0] > 0.5:
    result = ':) No Fire Detected'
else:
    result = ':( Fire Detected '

print(f'Prediction score: {prediction[0][0]:.4f}')
print(result)

plt.imshow(test_img)
plt.title(result)
plt.axis('off')
plt.show()

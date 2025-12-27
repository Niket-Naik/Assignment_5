# train_model.py
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("Setting up paths...")
BASE_PATH = r"C:\Users\Niket Naik\OneDrive\Desktop\python_code\a_5"
train_dir = os.path.join(BASE_PATH, "train")
valid_dir = os.path.join(BASE_PATH, "valid", "valid")

print(f"Train dir: {train_dir}")
print(f"Valid dir: {valid_dir}")

# Data generators
print("Creating data generators...")
train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

valid_gen = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

print(f"Found {train_gen.samples} training images")
print(f"Found {valid_gen.samples} validation images")

# Simple model
print("Building model...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train
print("Training model...")
history = model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=10,
    verbose=1
)

# Save
model.save('brain_tumor_final_model.h5')
print("✅ Model saved as 'brain_tumor_final_model.h5'")
print(f"Final accuracy: {history.history['val_accuracy'][-1]:.2%}")
import os
import tensorflow as tf

# --- DIAGNOSTIC CHECK ---
print("--- STARTING SYSTEM CHECK ---")

# Check 1: Are the folders in the right place?
if not os.path.exists('train') or not os.path.exists('test'):
    print("❌ ERROR: I cannot find the 'train' or 'test' folders!")
    print(f"Current Folder Location: {os.getcwd()}")
    print("Please make sure you unzipped the Kaggle data into this folder.")
else:
    print("✅ SUCCESS: Found 'train' and 'test' folders.")

# Check 2: Are there images inside?
train_count = sum([len(files) for r, d, files in os.walk("train")])
print(f"✅ Found {train_count} images to learn from.")

if train_count == 0:
    print("❌ ERROR: The folders are empty! Did you unzip them correctly?")
    exit()

# --- ACTUAL TRAINING STARTS HERE ---
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense

print("--- STARTING AI TRAINING ---")

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'train', target_size=(48, 48), batch_size=64, color_mode="grayscale", class_mode='categorical')

test_generator = test_datagen.flow_from_directory(
    'test', target_size=(48, 48), batch_size=64, color_mode="grayscale", class_mode='categorical')

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax') 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("🚀 AI is starting to study... please wait for the Epochs to appear.")
# --- REPLACEMENT TRAINING CODE ---

# Calculate exactly how many steps are needed to see every image once
STEP_SIZE_TRAIN = train_generator.n // train_generator.batch_size
STEP_SIZE_VALID = test_generator.n // test_generator.batch_size

print(f"Total images: {train_generator.n}")
print(f"Steps per epoch: {STEP_SIZE_TRAIN}")

# The "Forced" Training Command
model.fit(
    train_generator,
    steps_per_epoch=STEP_SIZE_TRAIN,
    epochs=20, # <--- Changed to 20
    validation_data=test_generator,
    validation_steps=STEP_SIZE_VALID,
    verbose=1  # Shows the progress bar
)

model.save('my_emotion_model.h5')
print("🎉 SUCCESS: Model saved after 20 epochs!")

model.save('my_emotion_model.h5')
print("🎉 FINISHED! Your model is saved.")
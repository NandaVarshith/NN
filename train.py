import tensorflow as tf
import numpy as np
import json
import os

from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization

# =============================
# PARAMETERS
# =============================

DATASET_PATH = "dataset"
IMG_SIZE = 300
BATCH_SIZE = 16

PHASE1_EPOCHS = 10
PHASE2_EPOCHS = 15
PHASE3_EPOCHS = 10

# =============================
# DATA AUGMENTATION
# =============================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=35,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.30,
    shear_range=0.20,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=(0.6, 1.4),
    fill_mode="nearest",
    validation_split=0.15
)

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

NUM_CLASSES = train_data.num_classes
class_names = list(train_data.class_indices.keys())

print("Detected classes:", class_names)

# Save class names
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# =============================
# LOAD EFFICIENTNETB3
# =============================

base_model = EfficientNetB3(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# =============================
# CLASSIFICATION HEAD
# =============================

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

# =============================
# CALLBACKS
# =============================

callbacks = [
    ModelCheckpoint(
        "best_plant_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        verbose=1
    )
]

# =============================
# PHASE 1
# =============================

print("\nPHASE 1: Training classifier head")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=PHASE1_EPOCHS,
    callbacks=callbacks
)

# =============================
# PHASE 2
# =============================

print("\nPHASE 2: Unfreezing last 120 layers")

for layer in base_model.layers[-120:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=PHASE2_EPOCHS,
    callbacks=callbacks
)

# =============================
# PHASE 3
# =============================

print("\nPHASE 3: Deep fine tuning (last 200 layers)")

for layer in base_model.layers[-200:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=PHASE3_EPOCHS,
    callbacks=callbacks
)

# =============================
# SAVE FINAL MODEL
# =============================

model.save("final_plant_species_model.keras")

print("\nTraining complete. Model saved!")
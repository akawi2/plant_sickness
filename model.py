# https://www.kaggle.com/code/sulaniishara/leafhealth-diagnose-corn-diseases-fast/notebook

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import models, layers
from tensorflow.keras.utils import plot_model
from tensorflow.keras.models import Model
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.models import load_model

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

from collections import defaultdict
import cv2

import os
import warnings
warnings.filterwarnings('ignore')

# Define the base directory
base_dir = './data_set/data'

# List the subdirectories 
classes = os.listdir(base_dir)
print("Classes found:", classes)

# Explore the number of images in each class
for cls in classes:
    cls_dir = os.path.join(base_dir, cls)
    num_images = len(os.listdir(cls_dir))
    print(f"Number of images in class {cls}: {num_images}")
    
    
# Check for image dimensions in each class (up to 5 samples per class)
image_shapes = {}

for cls in classes:
    cls_dir = os.path.join(base_dir, cls)
    img_files = os.listdir(cls_dir)[:5]  # Load up to 5 images in each class
    shapes = []
    for img_name in img_files:
        img_path = os.path.join(cls_dir, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            shapes.append(img.shape[:2])  # Collecting (height, width) of the image
    image_shapes[cls] = shapes

# Display image dimensions
for cls, dims in image_shapes.items():
    print(f"Sample image dimensions for class '{cls}': {dims}")
    
# Function to collect image size statistics
def collect_image_statistics(base_dir, classes):
    img_sizes = defaultdict(list)
    for cls in classes:
        cls_dir = os.path.join(base_dir, cls)
        for img_name in os.listdir(cls_dir):
            img_path = os.path.join(cls_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                height, width = img.shape[:2]
                img_sizes['Class'].append(cls)
                img_sizes['Height'].append(height)
                img_sizes['Width'].append(width)
    return pd.DataFrame(img_sizes)

# # Function to plot histograms of image heights and widths
# def plot_histograms(df):
#     plt.figure(figsize=(14, 6))
    
#     # Histogram for Heights
#     plt.subplot(1, 2, 1)
#     sns.histplot(data=df, x='Height', hue='Class', multiple='stack', palette='muted', bins=30)
#     plt.title('Histogram of Image Heights by Class')
#     plt.xlabel('Height (pixels)')
#     plt.ylabel('Count')
    
#     # Histogram for Widths
#     plt.subplot(1, 2, 2)
#     sns.histplot(data=df, x='Width', hue='Class', multiple='stack', palette='muted', bins=30)
#     plt.title('Histogram of Image Widths by Class')
#     plt.xlabel('Width (pixels)')
#     plt.ylabel('Count')
    
#     plt.tight_layout()
#     plt.show()

# # Function to plot a scatter plot of Height vs. Width
# def plot_scatter(df):
#     plt.figure(figsize=(8, 6))
#     sns.scatterplot(data=df, x='Width', y='Height', hue='Class', alpha=0.7, palette='muted')
#     plt.title('Scatter Plot of Image Width vs. Height by Class')
#     plt.xlabel('Width (pixels)')
#     plt.ylabel('Height (pixels)')
#     plt.legend(loc='upper right')
#     plt.show()

# # Main execution
# df_img_sizes = collect_image_statistics(base_dir, classes)
# plot_histograms(df_img_sizes)
# plot_scatter(df_img_sizes)

BATCH_SIZE = 32
IMAGE_SIZE = 256
CHANNELS=3
EPOCHS=15

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    base_dir,
    seed=123,
    shuffle=True,
    image_size=(IMAGE_SIZE,IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

class_names=dataset.class_names

def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    assert (train_split + val_split + test_split) == 1, "Splits must sum to 1"
    
    # Get the dataset size
    ds_size = ds.cardinality().numpy()
    print(f"Total dataset size: {ds_size}")
    
    if shuffle:
        shuffle_size = max(shuffle_size, ds_size)
        ds = ds.shuffle(shuffle_size, seed=123)

    # Calculate partition sizes
    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)
    test_size = ds_size - train_size - val_size  

    # Split the dataset
    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size + val_size)

    return train_ds, val_ds, test_ds

# Split the dataset
train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)

print(f"Training batches: {len(train_ds)}")   # Output the number of training batches
print(f"Validation batches: {len(val_ds)}")  # Output the number of validation batches
print(f"Testing batches: {len(test_ds)}")    # Output the number of testing batches

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)  # Removed shuffle
test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)  # Removed shuffle

resize_and_rescale = tf.keras.Sequential([
  tf.keras.layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),
  tf.keras.layers.Rescaling(1.0/255)
])

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
])

n_classes = 4

# Define the model
model = models.Sequential([
    layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),

    resize_and_rescale,
    data_augmentation,
    
    # First Convolution Block
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Second Convolution Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Third Convolution Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Fourth Convolution Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Global Average Pooling
    layers.GlobalAveragePooling2D(),

    # Dense Layers
    layers.Dropout(0.2),  
    layers.Dense(64, activation='relu'),
    layers.Dense(n_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.1,
    patience=3,
    verbose=1
)

# Add ModelCheckpoint to callbacks
model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath='best_model.keras',
    monitor='val_loss',
    save_best_only=True
)

callbacks = [early_stopping, reduce_lr, model_checkpoint]

# Extract labels for batched dataset
y_train = []
for _, y in train_ds.unbatch():
    y_train.append(y.numpy().item())  # Use item() to extract scalar value
y_train = np.array(y_train)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))

# Fit the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1,
    class_weight=class_weights,
    callbacks=callbacks  
)

# Evaluate the model on the test dataset
scores = model.evaluate(test_ds)
print("Test loss:", scores[0])
print("Test accuracy:", scores[1])


# Evaluate the model on the training dataset
train_scores = model.evaluate(train_ds)
print("Training loss:", train_scores[0])
print("Training accuracy:", train_scores[1])

# Evaluate the model on the validation dataset
val_scores = model.evaluate(val_ds)
print("Validation loss:", val_scores[0])
print("Validation accuracy:", val_scores[1])

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

# Plotting Training and Validation Accuracy and Loss
plt.figure(figsize=(10, 5))

# Training and Validation Accuracy
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')

# Training and Validation Loss
plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()

y_true = []
y_pred = []

for images, labels in test_ds:
    y_true.extend(labels.numpy())
    preds = model(images, training=False)
    y_pred.extend(tf.argmax(preds, axis=1).numpy())
    
# Generate Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_true, y_pred, target_names=class_names))
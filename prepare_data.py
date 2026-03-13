import tensorflow as tf
import numpy as np

def load_and_preprocess(data_dir, batch_size=32, shuffle=True):
    """
    Загрузка и предобработка изображений с ПРАВИЛЬНЫМ one-hot encoding
    
    Args:
        data_dir: Путь к директории с данными
        batch_size: Размер батча
        shuffle: Перемешивать ли данные
    """
    
    # Загрузка данных
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=(28, 28),
        color_mode='grayscale',
        label_mode='int',  # Сначала загружаем как int
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42  # Для воспроизводимости
    )
    
    # ИСПРАВЛЕНИЕ: Используем tf.one_hot вместо to_categorical
    def preprocess(images, labels):
        # Нормализация изображений [0, 255] -> [0, 1]
        images = tf.cast(images, tf.float32) / 255.0
        
        # One-hot encoding меток (5 классов!)
        labels = tf.one_hot(labels, depth=5)
        
        return images, labels
    
    # Применяем предобработку
    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Оптимизация производительности
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    return ds


# ========================================
# ЗАГРУЗКА ДАННЫХ
# ========================================
print("="*60)
print("ЗАГРУЗКА ДАННЫХ")
print("="*60)

train_ds = load_and_preprocess('dataset/train', batch_size=32, shuffle=True)

# ВАЖНО: Создаём test БЕЗ шума для корректных метрик
def load_test_without_noise(test_dir, batch_size=32):
    """Загружает только целевые символы из test (без шума)"""
    import os
    
    # Собираем пути к файлам вручную, фильтруя шум
    file_paths = []
    labels = []
    
    print("\nФильтрация test датасета (убираем шум):")
    total_files = 0
    noise_files = 0
    
    for class_id in range(5):
        class_dir = os.path.join(test_dir, f'class_{class_id}')
        class_target_count = 0
        class_noise_count = 0
        
        if not os.path.exists(class_dir):
            print(f"  ⚠️ Директория {class_dir} не найдена!")
            continue
        
        for filename in os.listdir(class_dir):
            total_files += 1
            
            # Пропускаем файлы с шумом
            if filename.startswith('noise_'):
                noise_files += 1
                class_noise_count += 1
                continue
            
            if filename.endswith('.png'):
                file_paths.append(os.path.join(class_dir, filename))
                labels.append(class_id)
                class_target_count += 1
        
        print(f"  Класс {class_id}: {class_target_count} целевых, "
              f"{class_noise_count} шумовых (отфильтровано)")
    
    print(f"\nИтого test (без шума):")
    print(f"  Всего файлов в test: {total_files}")
    print(f"  Отфильтровано шума: {noise_files}")
    print(f"  Осталось целевых: {len(file_paths)}")
    
    if len(file_paths) == 0:
        raise ValueError("КРИТИЧЕСКАЯ ОШИБКА: Test датасет пуст после фильтрации!")
    
    # Создаём dataset из путей
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    
    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=1)
        img = tf.image.resize(img, [28, 28])
        img = tf.cast(img, tf.float32) / 255.0
        label_onehot = tf.one_hot(label, depth=5)
        return img, label_onehot
    
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    return ds

test_ds = load_test_without_noise('dataset/test', batch_size=32)

print("✓ Данные загружены и подготовлены.")
print("⚠️  Test dataset содержит ТОЛЬКО целевые символы (шум исключён)")

# ========================================
# ПРОВЕРКА ДАННЫХ (КРИТИЧНО!)
# ========================================
print("\n" + "="*60)
print("ПРОВЕРКА КОРРЕКТНОСТИ ДАННЫХ")
print("="*60)

# Подсчёт количества образцов
train_count = 0
test_count = 0

for images, labels in train_ds:
    train_count += len(images)

for images, labels in test_ds:
    test_count += len(images)

print(f"\nКоличество образцов:")
print(f"  Train: {train_count}")
print(f"  Test:  {test_count}")
print(f"  Total: {train_count + test_count}")

# Проверка формата данных
for images, labels in train_ds.take(1):
    print(f"\nФорматы данных:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"\nДиапазон значений:")
    print(f"  Images min: {tf.reduce_min(images).numpy():.4f}")
    print(f"  Images max: {tf.reduce_max(images).numpy():.4f}")
    print(f"  Images mean: {tf.reduce_mean(images).numpy():.4f}")
    
    print(f"\nПроверка one-hot encoding:")
    print(f"  Первая метка: {labels[0].numpy()}")
    print(f"  Сумма (должна = 1.0): {tf.reduce_sum(labels[0]).numpy():.1f}")
    print(f"  Класс: {tf.argmax(labels[0]).numpy()}")
    
    # Проверка всех меток в батче
    label_sums = tf.reduce_sum(labels, axis=1)
    if tf.reduce_all(tf.abs(label_sums - 1.0) < 0.001):
        print(f"  ✓ Все метки корректно закодированы")
    else:
        print(f"  ✗ ОШИБКА: Некорректное кодирование меток!")

# Распределение классов
print(f"\nРаспределение классов в train:")
class_counts = {i: 0 for i in range(5)}  # 5 классов!

for _, labels in train_ds:
    for label in labels:
        class_idx = tf.argmax(label).numpy()
        class_counts[class_idx] += 1

total_samples = sum(class_counts.values())
for class_id, count in class_counts.items():
    percentage = (count / total_samples) * 100
    print(f"  Класс {class_id}: {count:4d} образцов ({percentage:5.1f}%)")

# Проверка баланса
max_count = max(class_counts.values())
min_count = min(class_counts.values())
imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

if imbalance_ratio > 2.0:
    print(f"\n⚠️  Дисбаланс классов: {imbalance_ratio:.1f}:1")
    print(f"   Рекомендация: использовать class_weight в fit()")
else:
    print(f"\n✓ Баланс классов приемлемый ({imbalance_ratio:.1f}:1)")

print("="*60 + "\n")

# ========================================
# ВИЗУАЛИЗАЦИЯ ПРИМЕРОВ (ОПЦИОНАЛЬНО)
# ========================================
def visualize_samples(dataset, num_samples=10, save_path='data_samples.png'):
    """Визуализация примеров из датасета"""
    import matplotlib.pyplot as plt
    
    for images, labels in dataset.take(1):
        plt.figure(figsize=(15, 3))
        num_to_show = min(num_samples, len(images))
        
        for i in range(num_to_show):
            plt.subplot(2, 5, i + 1)
            plt.imshow(images[i].numpy().squeeze(), cmap='gray')
            class_idx = tf.argmax(labels[i]).numpy()
            
            # Названия классов (из generate_dataset.py)
            class_names = ['!', '?', '@', '#', '$', 'noise']
            plt.title(f"Class {class_idx}: {class_names[class_idx]}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Примеры сохранены в '{save_path}'")
        plt.show()

# Раскомментируйте для визуализации:
# visualize_samples(train_ds, num_samples=10)

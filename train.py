from model import model
from prepare_data import train_ds, test_ds
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ========================================
# 1. ПРОВЕРКА БАЛАНСА КЛАССОВ
# ========================================
def check_data_distribution(dataset, name):
    """Проверка распределения классов"""
    all_labels = []
    total_samples = 0
    
    for _, labels in dataset:
        all_labels.extend(np.argmax(labels, axis=1))
        total_samples += len(labels)
    
    unique, counts = np.unique(all_labels, return_counts=True)
    print(f"\n{'='*50}")
    print(f"{name} — распределение классов:")
    print(f"{'='*50}")
    
    for cls, count in zip(unique, counts):
        print(f"  Класс {cls}: {count:4d} образцов ({count/total_samples*100:5.1f}%)")
    
    # Проверка дисбаланса
    imbalance_ratio = max(counts) / min(counts)
    if imbalance_ratio > 2.0:
        print(f"\n⚠️  ВНИМАНИЕ: Обнаружен дисбаланс классов!")
        print(f"   Соотношение: {imbalance_ratio:.1f}:1")
        print(f"   Рекомендация: использовать class_weight или SMOTE")
    else:
        print(f"\n✓ Баланс классов приемлемый (ratio: {imbalance_ratio:.1f}:1)")
    
    print(f"{'='*50}\n")
    return imbalance_ratio

# Проверяем распределение
train_imbalance = check_data_distribution(train_ds, "TRAIN")
val_imbalance = check_data_distribution(test_ds, "VALIDATION")

# ========================================
# 2. АУГМЕНТАЦИЯ ДАННЫХ (КРИТИЧНО!)
# ========================================
# ВАЖНО: Если train_ds — это tf.data.Dataset, нужна конвертация
# Для ImageDataGenerator требуется numpy массив
# Ниже — два варианта реализации

# ВАРИАНТ A: Если используется ImageDataGenerator (для numpy данных)
# Раскомментируйте этот блок, если у вас X_train, y_train в виде numpy
"""
datagen = ImageDataGenerator(
    rotation_range=15,          # Поворот ±15°
    width_shift_range=0.1,      # Сдвиг по горизонтали 10%
    height_shift_range=0.1,     # Сдвиг по вертикали 10%
    zoom_range=0.1,             # Зум ±10%
    shear_range=0.1,            # Искажение
    fill_mode='nearest'         # Заполнение пикселей
)

# Применяем аугментацию только к train
datagen.fit(X_train)
train_generator = datagen.flow(X_train, y_train, batch_size=64)
"""

# ВАРИАНТ B: Если используется tf.data.Dataset (текущий случай)
# ЛЁГКАЯ АУГМЕНТАЦИЯ (только яркость и контраст)
import tensorflow as tf

@tf.function
def augment(image, label):
    """
    ЛЁГКАЯ аугментация — только яркость и контраст
    Без сдвигов и шума, чтобы не искажать символы
    """
    
    # 1. Случайная яркость (±10%, меньше чем было)
    image = tf.image.random_brightness(image, max_delta=0.1)
    
    # 2. Случайный контраст (0.9 - 1.1, меньше чем было)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    
    # 3. Ограничиваем значения пикселей [0, 1]
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image, label

# Применяем лёгкую аугментацию
print("Применение ЛЁГКОЙ аугментации (яркость + контраст)...")
train_ds_augmented = train_ds.map(
    augment, 
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

print("✓ Лёгкая аугментация настроена")

# ========================================
# 3. CALLBACKS (КРИТИЧНО!)
# ========================================
callbacks = [
    # Early Stopping — останавливает обучение при росте val_loss
    EarlyStopping(
        monitor='val_loss',
        patience=5,              # Ждём 5 эпох без улучшения (было 7)
        restore_best_weights=True,
        verbose=1
    ),
    
    # ReduceLROnPlateau — снижает LR при застое
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,              # Уменьшаем LR в 2 раза
        patience=3,              # После 3 эпох без улучшения
        min_lr=1e-6,
        verbose=1
    ),
    
    # ModelCheckpoint — сохраняет лучшую модель
    ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
]

# ========================================
# 4. ОБУЧЕНИЕ С УЛУЧШЕНИЯМИ
# ========================================
print("\n" + "="*50)
print("НАЧАЛО ОБУЧЕНИЯ")
print("="*50 + "\n")

history = model.fit(
    train_ds_augmented,          # Используем аугментированные данные
    epochs=20,                   # УМЕНЬШЕНО: было 50, теперь 20
    validation_data=test_ds,
    callbacks=callbacks,         # Early stopping остановит раньше
    verbose=1
)

# ========================================
# 5. СОХРАНЕНИЕ И ВИЗУАЛИЗАЦИЯ
# ========================================
model.save('symbol_classifier_final.h5')
print("\n✓ Модель сохранена как 'symbol_classifier_final.h5'")
print("✓ Лучшая модель: 'best_model.h5'\n")

# Графики с улучшенной визуализацией
plt.style.use('seaborn-v0_8-darkgrid')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title('Точность модели', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Эпоха', fontsize=12)
axes[0].set_ylabel('Точность', fontsize=12)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Добавляем горизонтальную линию на уровне 0.5 (baseline)
axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random Baseline')

# Loss
axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Функция потерь', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Эпоха', fontsize=12)
axes[1].set_ylabel('Потери', fontsize=12)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
plt.show()

# ========================================
# 6. ИТОГОВЫЙ ОТЧЁТ
# ========================================
print("\n" + "="*50)
print("ИТОГОВЫЕ МЕТРИКИ")
print("="*50)

final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
best_val_acc = max(history.history['val_accuracy'])

print(f"Финальная train accuracy: {final_train_acc:.4f}")
print(f"Финальная val accuracy:   {final_val_acc:.4f}")
print(f"Лучшая val accuracy:      {best_val_acc:.4f}")
print(f"Разница (переобучение):   {final_train_acc - final_val_acc:.4f}")

if final_train_acc - final_val_acc < 0.15:
    print("\n✓ Переобучение под контролем!")
else:
    print("\n⚠️ Всё ещё есть переобучение — рассмотрите:")
    print("   • Увеличение Dropout")
    print("   • Усиление аугментации")
    print("   • Уменьшение размера модели")

print("="*50 + "\n")

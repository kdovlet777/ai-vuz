import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# ========================================
# ЗАГРУЗКА МОДЕЛИ
# ========================================
model = load_model('best_model.h5')  # Или 'symbol_classifier_final.h5'

# ========================================
# ЗАГРУЗКА TEST ДАННЫХ С РАЗДЕЛЕНИЕМ
# ========================================

def load_test_with_noise_detection(test_dir, batch_size=32):
    """
    Загружает test данные и разделяет их на целевые и шумовые
    """
    target_images = []
    target_labels = []
    noise_images = []
    noise_labels = []
    
    for class_id in range(5):
        class_dir = os.path.join(test_dir, f'class_{class_id}')
        
        for filename in os.listdir(class_dir):
            if not filename.endswith('.png'):
                continue
            
            # Загружаем изображение
            img_path = os.path.join(class_dir, filename)
            img = tf.keras.preprocessing.image.load_img(
                img_path, 
                color_mode='grayscale', 
                target_size=(28, 28)
            )
            img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            
            # Разделяем по префиксу в имени файла
            if filename.startswith('noise_'):
                noise_images.append(img_array)
                noise_labels.append(class_id)
            else:
                target_images.append(img_array)
                target_labels.append(class_id)
    
    # Конвертируем в numpy массивы
    target_images = np.array(target_images)
    target_labels = np.array(target_labels)
    noise_images = np.array(noise_images)
    noise_labels = np.array(noise_labels)
    
    return target_images, target_labels, noise_images, noise_labels

print("Загрузка test данных...")
target_images, target_labels, noise_images, noise_labels = load_test_with_noise_detection('dataset/test')

print(f"\nРазмер датасета:")
print(f"  Целевые: {len(target_images)} изображений")
print(f"  Шумовые: {len(noise_images)} изображений")

# ========================================
# ОЦЕНКА НА ЦЕЛЕВЫХ СИМВОЛАХ
# ========================================
print("\n" + "="*60)
print("ОЦЕНКА НА ЦЕЛЕВЫХ СИМВОЛАХ")
print("="*60)

target_predictions = model.predict(target_images, verbose=0)
target_pred_classes = np.argmax(target_predictions, axis=1)
target_correct = np.sum(target_pred_classes == target_labels)
target_accuracy = target_correct / len(target_labels)

print(f"Точность на целевых: {target_accuracy:.4f} ({target_correct}/{len(target_labels)})")

# Confusion matrix для целевых
from sklearn.metrics import confusion_matrix, classification_report

cm_target = confusion_matrix(target_labels, target_pred_classes)
print("\nConfusion Matrix (целевые):")
print(cm_target)

symbols = ['!', '?', '@', '#', '$']
print("\nClassification Report (целевые):")
print(classification_report(target_labels, target_pred_classes, target_names=symbols))

# ========================================
# ОЦЕНКА НА ШУМОВЫХ СИМВОЛАХ
# ========================================
print("\n" + "="*60)
print("ОЦЕНКА НА ШУМОВЫХ СИМВОЛАХ")
print("="*60)

noise_predictions = model.predict(noise_images, verbose=0)
noise_pred_classes = np.argmax(noise_predictions, axis=1)
noise_max_probs = np.max(noise_predictions, axis=1)

# Метрика 1: Средняя уверенность модели на шуме (должна быть НИЗКОЙ)
mean_confidence_on_noise = np.mean(noise_max_probs)
print(f"Средняя уверенность на шуме: {mean_confidence_on_noise:.4f}")
print(f"  (Чем НИЖЕ, тем лучше — модель не уверена в шуме)")

# Метрика 2: Процент шума с низкой уверенностью (<0.6)
LOW_CONFIDENCE_THRESHOLD = 0.6
low_confidence_count = np.sum(noise_max_probs < LOW_CONFIDENCE_THRESHOLD)
low_confidence_rate = low_confidence_count / len(noise_max_probs)
print(f"\nШум с низкой уверенностью (<{LOW_CONFIDENCE_THRESHOLD}): "
      f"{low_confidence_rate:.2%} ({low_confidence_count}/{len(noise_max_probs)})")

# Метрика 3: False Positive Rate (шум, предсказанный как целевой с высокой уверенностью)
HIGH_CONFIDENCE_THRESHOLD = 0.8
false_positives = np.sum(noise_max_probs >= HIGH_CONFIDENCE_THRESHOLD)
fp_rate = false_positives / len(noise_max_probs)
print(f"False Positives (уверенность >{HIGH_CONFIDENCE_THRESHOLD}): "
      f"{fp_rate:.2%} ({false_positives}/{len(noise_max_probs)})")

# Распределение предсказаний на шуме
print(f"\nРаспределение предсказаний шума по классам:")
for class_id in range(5):
    count = np.sum(noise_pred_classes == class_id)
    print(f"  Класс {class_id} ({symbols[class_id]}): {count} ({count/len(noise_pred_classes)*100:.1f}%)")

# ========================================
# ИТОГОВАЯ ОЦЕНКА
# ========================================
print("\n" + "="*60)
print("ИТОГОВАЯ ОЦЕНКА МОДЕЛИ")
print("="*60)

print(f"\n✓ Точность на целевых символах: {target_accuracy:.2%}")
print(f"✓ Средняя уверенность на шуме:  {mean_confidence_on_noise:.2%} (чем ниже, тем лучше)")
print(f"✓ False Positive Rate:          {fp_rate:.2%} (чем ниже, тем лучше)")

# Общая оценка качества
if target_accuracy > 0.85 and mean_confidence_on_noise < 0.6 and fp_rate < 0.1:
    print("\n🎉 ОТЛИЧНАЯ МОДЕЛЬ!")
    print("   - Высокая точность на целевых")
    print("   - Низкая уверенность на шуме")
    print("   - Малый процент ложных срабатываний")
elif target_accuracy > 0.75:
    print("\n✅ ХОРОШАЯ МОДЕЛЬ")
    print("   - Приемлемая точность на целевых")
    if mean_confidence_on_noise > 0.7:
        print("   ⚠️ Но модель слишком уверена на шуме — добавьте регуляризацию")
else:
    print("\n⚠️ МОДЕЛЬ ТРЕБУЕТ УЛУЧШЕНИЯ")
    print("   - Низкая точность на целевых символах")

# ========================================
# ВИЗУАЛИЗАЦИЯ
# ========================================

# График распределения уверенности
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.hist(np.max(target_predictions, axis=1), bins=30, alpha=0.7, label='Целевые', color='green')
plt.hist(noise_max_probs, bins=30, alpha=0.7, label='Шум', color='red')
plt.axvline(x=LOW_CONFIDENCE_THRESHOLD, color='orange', linestyle='--', label=f'Порог {LOW_CONFIDENCE_THRESHOLD}')
plt.xlabel('Максимальная уверенность')
plt.ylabel('Количество')
plt.title('Распределение уверенности модели')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Confusion matrix для шума
cm_noise = confusion_matrix(noise_labels, noise_pred_classes)
plt.imshow(cm_noise, cmap='Reds', interpolation='nearest')
plt.colorbar()
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс (на самом деле шум)')
plt.title('Confusion Matrix для шума')
plt.xticks(range(5), symbols)
plt.yticks(range(5), symbols)

for i in range(5):
    for j in range(5):
        plt.text(j, i, str(cm_noise[i, j]), ha='center', va='center', color='white')

plt.tight_layout()
plt.savefig('evaluation_with_noise.png', dpi=150)
print(f"\n✓ Графики сохранены в 'evaluation_with_noise.png'")
plt.show()

# ========================================
# ПРИМЕРЫ ОШИБОК
# ========================================
print("\n" + "="*60)
print("ПРИМЕРЫ ОШИБОК")
print("="*60)

# Ошибки на целевых
target_errors_idx = np.where(target_pred_classes != target_labels)[0]
if len(target_errors_idx) > 0:
    print(f"\nОшибки на целевых символах ({len(target_errors_idx)} из {len(target_labels)}):")
    for idx in target_errors_idx[:5]:  # Показываем первые 5
        true_class = target_labels[idx]
        pred_class = target_pred_classes[idx]
        confidence = np.max(target_predictions[idx])
        print(f"  Истинный: {symbols[true_class]}, "
              f"Предсказан: {symbols[pred_class]} "
              f"(уверенность: {confidence:.2f})")

# Высокоуверенные ложные срабатывания на шуме
high_conf_noise_idx = np.where(noise_max_probs >= HIGH_CONFIDENCE_THRESHOLD)[0]
if len(high_conf_noise_idx) > 0:
    print(f"\nШум с высокой уверенностью ({len(high_conf_noise_idx)} из {len(noise_max_probs)}):")
    for idx in high_conf_noise_idx[:5]:
        pred_class = noise_pred_classes[idx]
        confidence = noise_max_probs[idx]
        print(f"  Предсказан как: {symbols[pred_class]} (уверенность: {confidence:.2f})")

print("\n" + "="*60)

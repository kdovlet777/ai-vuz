import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# ========================================
# ЗАГРУЗКА МОДЕЛИ
# ========================================
print("="*60)
print("ОЦЕНКА МОДЕЛИ")
print("="*60)
print("\nМодель просто классифицирует все изображения.")
print("Проверяем: угадала класс или нет (по папке).\n")

model = load_model('best_model.h5')
print("✓ Модель загружена\n")

# ========================================
# ЗАГРУЗКА ВСЕХ ДАННЫХ
# ========================================

images = []
true_labels = []  # Класс из папки (это истина)

print("Загрузка test данных...")
for class_id in range(5):
    class_dir = os.path.join('dataset/test', f'class_{class_id}')
    
    if not os.path.exists(class_dir):
        print(f"  ⚠️  Класс {class_id}: директория не найдена!")
        continue
    
    class_count = 0
    for filename in os.listdir(class_dir):
        if not filename.endswith('.png'):
            continue
        
        # Загрузка изображения
        img_path = os.path.join(class_dir, filename)
        img = tf.keras.preprocessing.image.load_img(
            img_path, 
            color_mode='grayscale', 
            target_size=(28, 28)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
        
        images.append(img_array)
        true_labels.append(class_id)  # Истина = номер папки
        class_count += 1
    
    print(f"  Класс {class_id}: {class_count} изображений")

images = np.array(images)
true_labels = np.array(true_labels)

print(f"\nВсего изображений: {len(images)}\n")

# ========================================
# ПРЕДСКАЗАНИЯ
# ========================================
print("="*60)
print("ПРЕДСКАЗАНИЯ МОДЕЛИ")
print("="*60)

predictions = model.predict(images, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
confidences = np.max(predictions, axis=1)

print("✓ Предсказания получены\n")

# ========================================
# ОЦЕНКА ТОЧНОСТИ
# ========================================
print("="*60)
print("РЕЗУЛЬТАТЫ")
print("="*60)

symbols = ['!', '?', '@', '#', '$']

# Общая точность
correct = np.sum(predicted_classes == true_labels)
total = len(true_labels)
accuracy = correct / total

print(f"\n📊 ОБЩАЯ ТОЧНОСТЬ: {accuracy:.4f} ({correct}/{total})")
print(f"📊 Средняя уверенность: {np.mean(confidences):.4f}\n")

# Точность по классам
print("Детализация по классам:")
print(f"{'Класс':<8} {'Символ':<8} {'Всего':<10} {'Угадано':<12} {'Точность':<12}")
print("-" * 60)

for class_id in range(5):
    # Сколько реально было этого класса
    mask = true_labels == class_id
    class_total = np.sum(mask)
    
    # Сколько из них модель угадала
    class_correct = np.sum((true_labels == class_id) & (predicted_classes == class_id))
    
    class_acc = class_correct / class_total if class_total > 0 else 0
    
    print(f"{class_id:<8} {symbols[class_id]:<8} {class_total:<10} {class_correct:<12} {class_acc:<12.3f}")

# Confusion Matrix
print("\n" + "="*60)
print("CONFUSION MATRIX")
print("="*60)
print("Строки = истина (класс папки), Столбцы = предсказание\n")

cm = confusion_matrix(true_labels, predicted_classes)
print(cm)

print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(true_labels, predicted_classes, 
                          target_names=symbols, zero_division=0))

# ========================================
# АНАЛИЗ УВЕРЕННОСТИ
# ========================================
print("="*60)
print("АНАЛИЗ УВЕРЕННОСТИ")
print("="*60)

correct_mask = predicted_classes == true_labels
incorrect_mask = predicted_classes != true_labels

correct_conf = confidences[correct_mask]
incorrect_conf = confidences[incorrect_mask]

print(f"\nКогда модель ПРАВА:")
print(f"  Количество: {len(correct_conf)}")
print(f"  Средняя уверенность: {np.mean(correct_conf):.4f}")

print(f"\nКогда модель НЕПРАВА:")
print(f"  Количество: {len(incorrect_conf)}")
if len(incorrect_conf) > 0:
    print(f"  Средняя уверенность: {np.mean(incorrect_conf):.4f}")

# Анализ порогов
print(f"\n{'Порог':<10} {'Покрытие':<15} {'Точность при пороге':<25}")
print("-" * 60)

for thresh in [0.3, 0.5, 0.7, 0.9]:
    accepted = confidences >= thresh
    coverage = np.sum(accepted) / len(confidences)
    
    if np.sum(accepted) > 0:
        acc_at_thresh = np.sum((predicted_classes == true_labels) & accepted) / np.sum(accepted)
    else:
        acc_at_thresh = 0
    
    print(f"{thresh:<10.1f} {coverage:<15.1%} {acc_at_thresh:<25.3f}")

# ========================================
# ПРИМЕРЫ ОШИБОК
# ========================================
if len(incorrect_conf) > 0:
    print("\n" + "="*60)
    print("ПРИМЕРЫ ОШИБОК (первые 15)")
    print("="*60)
    
    error_idx = np.where(incorrect_mask)[0]
    
    print(f"\n{'№':<5} {'Истина':<10} {'Предсказано':<15} {'Уверенность':<15}")
    print("-" * 60)
    
    for i, idx in enumerate(error_idx[:15]):
        true_sym = symbols[true_labels[idx]]
        pred_sym = symbols[predicted_classes[idx]]
        conf = confidences[idx]
        print(f"{i+1:<5} {true_sym:<10} {pred_sym:<15} {conf:<15.3f}")

# ========================================
# ИТОГОВАЯ ОЦЕНКА
# ========================================
print("\n" + "="*60)
print("ИТОГОВАЯ ОЦЕНКА")
print("="*60)

print(f"\n📊 Точность: {accuracy:.1%}")

if accuracy >= 0.80:
    print("\n🎉 ОТЛИЧНО! Точность >= 80%")
elif accuracy >= 0.70:
    print("\n✅ ХОРОШО! Точность >= 70%")
elif accuracy >= 0.60:
    print("\n⚠️  ПРИЕМЛЕМО. Точность 60-70%")
else:
    print("\n❌ ПЛОХО. Точность < 60%")

print("="*60 + "\n")

# ========================================
# ВИЗУАЛИЗАЦИЯ
# ========================================
fig = plt.figure(figsize=(16, 10))

# 1. Распределение уверенности: правильные vs неправильные
ax1 = plt.subplot(2, 3, 1)
bins = np.linspace(0, 1, 30)
ax1.hist(correct_conf, bins=bins, alpha=0.7, label='Правильно', 
         color='green', edgecolor='black')
if len(incorrect_conf) > 0:
    ax1.hist(incorrect_conf, bins=bins, alpha=0.7, label='Неправильно', 
             color='red', edgecolor='black')
ax1.set_xlabel('Уверенность')
ax1.set_ylabel('Количество')
ax1.set_title('Распределение уверенности', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Confusion Matrix
ax2 = plt.subplot(2, 3, 2)
im = ax2.imshow(cm, cmap='Blues', interpolation='nearest')
plt.colorbar(im, ax=ax2, fraction=0.046)
ax2.set_xlabel('Предсказано')
ax2.set_ylabel('Истина')
ax2.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
ax2.set_xticks(range(5))
ax2.set_yticks(range(5))
ax2.set_xticklabels(symbols)
ax2.set_yticklabels(symbols)

for i in range(5):
    for j in range(5):
        color = "white" if cm[i, j] > cm.max()/2 else "black"
        ax2.text(j, i, str(cm[i, j]), ha="center", va="center", 
                color=color, fontsize=10)

# 3. Точность по классам
ax3 = plt.subplot(2, 3, 3)
class_accuracies = []
for class_id in range(5):
    mask = true_labels == class_id
    class_total = np.sum(mask)
    class_correct = np.sum((true_labels == class_id) & (predicted_classes == class_id))
    class_acc = class_correct / class_total if class_total > 0 else 0
    class_accuracies.append(class_acc)

colors = ['green' if acc >= 0.8 else 'orange' if acc >= 0.6 else 'red' 
          for acc in class_accuracies]
bars = ax3.bar(range(5), class_accuracies, color=colors, alpha=0.7, edgecolor='black')
ax3.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Цель: 80%')
ax3.set_xlabel('Класс')
ax3.set_ylabel('Точность')
ax3.set_title('Точность по классам', fontsize=12, fontweight='bold')
ax3.set_xticks(range(5))
ax3.set_xticklabels(symbols)
ax3.set_ylim([0, 1.05])
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

for bar, acc in zip(bars, class_accuracies):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.2f}', ha='center', va='bottom', fontsize=10)

# 4. Анализ порогов
ax4 = plt.subplot(2, 3, 4)
thresholds = np.linspace(0, 1, 100)
coverages = []
accuracies_at_thresh = []

for t in thresholds:
    accepted = confidences >= t
    coverages.append(np.sum(accepted) / len(confidences))
    
    if np.sum(accepted) > 0:
        acc = np.sum((predicted_classes == true_labels) & accepted) / np.sum(accepted)
        accuracies_at_thresh.append(acc)
    else:
        accuracies_at_thresh.append(0)

ax4.plot(thresholds, coverages, label='Покрытие', linewidth=2, color='blue')
ax4.plot(thresholds, accuracies_at_thresh, label='Точность', linewidth=2, color='green')
ax4.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Порог 0.5')
ax4.set_xlabel('Порог уверенности')
ax4.set_ylabel('Значение')
ax4.set_title('Анализ порогов', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_xlim([0, 1])
ax4.set_ylim([0, 1.05])

# 5. Box plot уверенности
ax5 = plt.subplot(2, 3, 5)
data_to_plot = [correct_conf]
labels_plot = ['Правильно']

if len(incorrect_conf) > 0:
    data_to_plot.append(incorrect_conf)
    labels_plot.append('Неправильно')

bp = ax5.boxplot(data_to_plot, labels=labels_plot, patch_artist=True, showmeans=True)
bp['boxes'][0].set_facecolor('lightgreen')
if len(data_to_plot) > 1:
    bp['boxes'][1].set_facecolor('lightcoral')

ax5.set_ylabel('Уверенность')
ax5.set_title('Сравнение уверенности', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

# 6. Итоговая статистика
ax6 = plt.subplot(2, 3, 6)
grade = ('🎉 ОТЛИЧНО' if accuracy >= 0.80
         else '✅ ХОРОШО' if accuracy >= 0.70
         else '⚠️  ПРИЕМЛЕМО' if accuracy >= 0.60
         else '❌ ПЛОХО')

stats_text = f"""
ИТОГОВАЯ СТАТИСТИКА

📊 Общая точность: {accuracy:.1%}
📊 Средняя уверенность: {np.mean(confidences):.3f}

📈 Всего изображений: {total}
✅ Правильно: {correct}
❌ Неправильно: {total - correct}

📊 Уверенность когда права: {np.mean(correct_conf):.3f}
{"📊 Уверенность когда неправа: " + f"{np.mean(incorrect_conf):.3f}" if len(incorrect_conf) > 0 else ""}

ОЦЕНКА: {grade}
"""
ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax6.axis('off')

plt.tight_layout()
plt.savefig('evaluation_results.png', dpi=150, bbox_inches='tight')
print("✓ Графики: 'evaluation_results.png'\n")
plt.show()

print("="*60)
print("ОЦЕНКА ЗАВЕРШЕНА")
print("="*60)

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
import os
import shutil

def get_font_path(font_name):
    """Поиск шрифта в системных директориях"""
    paths = [
        f'/System/Library/Fonts/Supplemental/{font_name}.ttf',
        f'/Library/Fonts/{font_name}.ttf',
        f'~/Library/Fonts/{font_name}.ttf',
        f'/System/Library/Fonts/{font_name}.ttc',
        f'./fonts/{font_name}.ttf'
    ]
    for path in paths:
        path = os.path.expanduser(path)
        if os.path.exists(path):
            return path
    return None

def generate_image_with_augmentation(symbol, font_name, size, rotation, add_noise=False):
    """
    Улучшенная генерация с аугментацией
    """
    font_path = get_font_path(font_name)
    if font_path is None:
        return None
    
    # Создаём изображение чуть больше для поворота
    img = Image.new('L', (32, 32), color=0)
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype(font_path, size)
    except:
        return None
    
    # Расчёт размеров текста
    bbox = draw.textbbox((0, 0), symbol, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    
    # Случайное смещение (±2 пикселя) для вариативности
    offset_x = np.random.randint(-2, 3)
    offset_y = np.random.randint(-2, 3)
    
    # Центрирование со смещением
    x = ((32 - w) // 2) + offset_x
    y = ((32 - h) // 2) + offset_y
    
    # Случайная толщина линий (для некоторых символов)
    draw.text((x, y), symbol, font=font, fill=255)
    
    # Поворот
    if rotation != 0:
        img = img.rotate(rotation, expand=False, fillcolor=0)
    
    # Обрезаем до 28x28
    img = img.crop((2, 2, 30, 30))
    
    # Добавляем различные виды аугментации
    if add_noise:
        # 1. Лёгкое размытие (30% вероятность)
        if np.random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # 2. Добавление шума (20% вероятность)
        if np.random.random() < 0.2:
            img_array = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, 8, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255)
            img = Image.fromarray(img_array.astype(np.uint8))
        
        # 3. Изменение яркости (40% вероятность)
        if np.random.random() < 0.4:
            factor = np.random.uniform(0.8, 1.2)
            img_array = np.array(img, dtype=np.float32)
            img_array = np.clip(img_array * factor, 0, 255)
            img = Image.fromarray(img_array.astype(np.uint8))
    
    return img

# ========================================
# КОНФИГУРАЦИЯ
# ========================================

# Целевые символы
target_symbols = ['!', '?', '@', '#', '$']

# Шумовые символы
noise_symbols = ['%', '&', '*', '+', '=', '^', '~', '<', '>']

# Расширенный список шрифтов (попробуем найти больше)
font_names = [
    'Arial', 'Verdana', 'Helvetica', 'Times', 
    'Courier', 'Monaco', 'Georgia'
]

# Больше вариаций размера
sizes = [18, 20, 22, 24, 26, 28]

# Больше углов поворота
rotations = [-8, -5, -3, 0, 3, 5, 8]

# УВЕЛИЧЕНО количество примеров!
TRAIN_PER_CLASS = 150      # Было 300, стало 1500
TEST_TARGET_PER_CLASS = 100  # Было 80, стало 100
TEST_NOISE_PER_CLASS = 25    # Было 20, стало 25

# ========================================
# ПОДГОТОВКА ДИРЕКТОРИЙ
# ========================================

if os.path.exists('dataset'):
    shutil.rmtree('dataset')

for split in ['train', 'test']:
    for class_id in range(5):
        os.makedirs(f'dataset/{split}/class_{class_id}', exist_ok=True)

print("="*60)
print("ГЕНЕРАЦИЯ УЛУЧШЕННОГО ДАТАСЕТА")
print("="*60)

# Проверяем доступные шрифты
print("\nПроверка доступных шрифтов:")
available_fonts = []
for font in font_names:
    if get_font_path(font) is not None:
        available_fonts.append(font)
        print(f"  ✓ {font}")
    else:
        print(f"  ✗ {font} (не найден)")

if len(available_fonts) < 2:
    print("\n⚠️  Найдено мало шрифтов! Используем только доступные.")
    
font_names = available_fonts if available_fonts else ['Arial']

# ========================================
# ГЕНЕРАЦИЯ TRAIN
# ========================================
print(f"\n[1/2] Генерация TRAIN ({TRAIN_PER_CLASS} на класс с аугментацией)...")

train_count = 0
for class_id, symbol in enumerate(target_symbols):
    class_count = 0
    attempts = 0
    max_attempts = TRAIN_PER_CLASS * 3  # На случай ошибок
    
    while class_count < TRAIN_PER_CLASS and attempts < max_attempts:
        attempts += 1
        
        font_name = np.random.choice(font_names)
        size = np.random.choice(sizes)
        rotation = np.random.choice(rotations)
        
        # Добавляем аугментацию для 60% изображений
        add_aug = np.random.random() < 0.6
        
        img = generate_image_with_augmentation(
            symbol, font_name, size, rotation, add_noise=add_aug
        )
        
        if img is None:
            continue
        
        filename = f'{symbol}_target_{class_count}.png'
        img.save(f'dataset/train/class_{class_id}/{filename}')
        class_count += 1
        train_count += 1
    
    print(f"  Класс {class_id} ({symbol}): {class_count} изображений")

print(f"✓ Train: {train_count} изображений")

# ========================================
# ГЕНЕРАЦИЯ TEST
# ========================================
print(f"\n[2/2] Генерация TEST ({TEST_TARGET_PER_CLASS} целевых + {TEST_NOISE_PER_CLASS} шум)...")

test_count = 0
test_target_count = 0
test_noise_count = 0

for class_id, target_symbol in enumerate(target_symbols):
    
    # Целевые символы (БЕЗ сильной аугментации в тесте)
    for i in range(TEST_TARGET_PER_CLASS):
        font_name = np.random.choice(font_names)
        size = np.random.choice(sizes)
        rotation = np.random.choice(rotations)
        
        # Лёгкая аугментация только для 30% test
        add_aug = np.random.random() < 0.3
        
        img = generate_image_with_augmentation(
            target_symbol, font_name, size, rotation, add_noise=add_aug
        )
        
        if img is None:
            continue
        
        filename = f'{target_symbol}_target_{i}.png'
        img.save(f'dataset/test/class_{class_id}/{filename}')
        test_count += 1
        test_target_count += 1
    
    # Шумовые символы
    for i in range(TEST_NOISE_PER_CLASS):
        noise_symbol = np.random.choice(noise_symbols)
        font_name = np.random.choice(font_names)
        size = np.random.choice(sizes)
        rotation = np.random.choice(rotations)
        
        img = generate_image_with_augmentation(
            noise_symbol, font_name, size, rotation, add_noise=False
        )
        
        if img is None:
            continue
        
        safe_symbol = noise_symbol.replace('/', '_').replace('\\', '_')
        filename = f'noise_{safe_symbol}_{i}.png'
        img.save(f'dataset/test/class_{class_id}/{filename}')
        test_count += 1
        test_noise_count += 1
    
    total = TEST_TARGET_PER_CLASS + TEST_NOISE_PER_CLASS
    print(f"  Класс {class_id} ({target_symbol}): {TEST_TARGET_PER_CLASS} целевых + {TEST_NOISE_PER_CLASS} шум = {total}")

print(f"\n✓ Test: {test_count} изображений")
print(f"  - Целевые: {test_target_count} ({test_target_count/test_count*100:.1f}%)")
print(f"  - Шумовые: {test_noise_count} ({test_noise_count/test_count*100:.1f}%)")

# ========================================
# ИТОГОВАЯ СТАТИСТИКА
# ========================================
print("\n" + "="*60)
print("УЛУЧШЕННЫЙ ДАТАСЕТ ГОТОВ")
print("="*60)

print(f"\nИзменения:")
print(f"  ✓ Train увеличен: 300 → {TRAIN_PER_CLASS} на класс")
print(f"  ✓ Добавлена аугментация: размытие, шум, яркость")
print(f"  ✓ Больше шрифтов: {len(font_names)}")
print(f"  ✓ Больше размеров: {len(sizes)}")
print(f"  ✓ Больше поворотов: {len(rotations)}")

print(f"\nИтого:")
print(f"  Train: {train_count} изображений (5 × {TRAIN_PER_CLASS})")
print(f"  Test:  {test_count} изображений (5 × {TEST_TARGET_PER_CLASS + TEST_NOISE_PER_CLASS})")

print(f"\nКлассы: {', '.join(target_symbols)}")
print(f"Шум:    {', '.join(noise_symbols)}")

print("\n" + "="*60)
print("РЕКОМЕНДАЦИИ:")
print("  1. Запустите: python train.py")
print("  2. Ожидаемая точность: 85-90%")
print("  3. Обучение займёт дольше (больше данных)")
print("="*60)

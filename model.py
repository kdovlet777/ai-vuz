from tensorflow.keras import models, layers, regularizers
from tensorflow.keras.optimizers import Adam

def create_model(version='balanced'):
    """
    Создание модели для классификации 28x28 изображений на 6 классов
    
    Args:
        version (str): Версия архитектуры
            - 'balanced' (рекомендуется): Баланс между сложностью и обобщением
            - 'simple': Минималистичная архитектура для малых датасетов
            - 'deep': Более глубокая архитектура (если данных >10k)
    
    Returns:
        Скомпилированная Keras модель
    """
    
    if version == 'simple':
        # ========================================
        # ПРОСТАЯ АРХИТЕКТУРА (для датасетов <5000 образцов)
        # ========================================
        model = models.Sequential([
            # Один Conv блок для базовых признаков
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(28, 28, 1),
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            # Второй Conv блок для сложных паттернов
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),
            
            # Классификация
            layers.Flatten(),
            layers.Dropout(0.5),  # КРИТИЧНО: высокий Dropout
            
            # Прямо к выходу (без промежуточного Dense)
            layers.Dense(6, activation='softmax')
        ])
        
        learning_rate = 0.003  # ЗОЛОТАЯ СЕРЕДИНА (было 0.01 - быстро, 0.001 - медленно)
    
    elif version == 'deep':
        # ========================================
        # ГЛУБОКАЯ АРХИТЕКТУРА (для датасетов >10000 образцов)
        # ========================================
        model = models.Sequential([
            # Первый Conv блок
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(28, 28, 1),
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Второй Conv блок
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            
            # Третий Conv блок
            layers.Conv2D(128, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),
            
            # Классификация
            layers.Flatten(),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu',
                        kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(6, activation='softmax')
        ])
        
        learning_rate = 0.0005
    
    else:  # version == 'balanced' (по умолчанию)
        # ========================================
        # СБАЛАНСИРОВАННАЯ АРХИТЕКТУРА (рекомендуется)
        # Оптимизирована для обнаружения символов в шуме
        # Датасет: 1500 train (5 классов)
        # ========================================
        model = models.Sequential([
            # Первый Conv блок — выявление простых признаков (границы, углы)
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(28, 28, 1),
                         kernel_regularizer=regularizers.l2(0.0005)),  # Средняя регуляризация
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),  # Усилен Dropout
            
            # Второй Conv блок — сложные паттерны и формы
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(0.0005)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.35),  # Усилен Dropout
            
            # Переход к полносвязным слоям
            layers.Flatten(),
            layers.Dropout(0.5),  # Вернули сильный Dropout
            
            # Один промежуточный Dense слой
            layers.Dense(64, activation='relu',
                        kernel_regularizer=regularizers.l2(0.0005)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),  # Вернули сильный Dropout,
            
            # Выходной слой — 5 классов (целевые символы)
            layers.Dense(5, activation='softmax')
        ])
        
        learning_rate = 0.001
    
    # ========================================
    # КОМПИЛЯЦИЯ МОДЕЛИ
    # ========================================
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# ========================================
# ДОПОЛНИТЕЛЬНЫЕ ФУНКЦИИ
# ========================================

def create_model_with_custom_params(
    num_conv_blocks=2,
    filters=[32, 64],
    dense_units=64,
    dropout_rate=0.5,
    l2_reg=0.001,
    learning_rate=0.001
):
    """
    Создание модели с настраиваемыми параметрами для экспериментов
    
    Args:
        num_conv_blocks (int): Количество свёрточных блоков (1-3)
        filters (list): Количество фильтров в каждом блоке
        dense_units (int): Нейронов в промежуточном Dense слое (0 = без слоя)
        dropout_rate (float): Коэффициент Dropout (0.3-0.6)
        l2_reg (float): Коэффициент L2-регуляризации
        learning_rate (float): Learning rate оптимизатора
    """
    model = models.Sequential()
    
    # Добавляем Conv блоки
    for i in range(num_conv_blocks):
        if i == 0:
            model.add(layers.Conv2D(
                filters[i], (3, 3), activation='relu',
                input_shape=(28, 28, 1),
                kernel_regularizer=regularizers.l2(l2_reg)
            ))
        else:
            model.add(layers.Conv2D(
                filters[i], (3, 3), activation='relu',
                kernel_regularizer=regularizers.l2(l2_reg)
            ))
        
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(dropout_rate * 0.5))  # Половина от основного Dropout
    
    # Классификационная часть
    model.add(layers.Flatten())
    model.add(layers.Dropout(dropout_rate))
    
    # Промежуточный Dense (опционально)
    if dense_units > 0:
        model.add(layers.Dense(
            dense_units, activation='relu',
            kernel_regularizer=regularizers.l2(l2_reg)
        ))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout_rate))
    
    # Выход
    model.add(layers.Dense(6, activation='softmax'))
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def print_model_info(model):
    """Вывод информации о модели"""
    print("\n" + "="*60)
    print("АРХИТЕКТУРА МОДЕЛИ")
    print("="*60)
    model.summary()
    
    total_params = model.count_params()
    print(f"\n{'='*60}")
    print(f"Всего параметров: {total_params:,}")
    
    if total_params < 100000:
        print("✓ Размер модели: ОПТИМАЛЬНЫЙ для 28×28 задачи")
    elif total_params < 500000:
        print("⚠️ Размер модели: СРЕДНИЙ — возможно переобучение")
    else:
        print("⚠️ Размер модели: БОЛЬШОЙ — высокий риск переобучения!")
    
    print("="*60 + "\n")


# ========================================
# СОЗДАНИЕ МОДЕЛИ ПО УМОЛЧАНИЮ
# ========================================
if __name__ == "__main__":
    # Выберите версию в зависимости от размера датасета:
    # 'simple' — для <5000 образцов
    # 'balanced' — для 5000-10000 образцов (рекомендуется)
    # 'deep' — для >10000 образцов
    
    model = create_model(version='balanced')
    print_model_info(model)
    
    print("Модель успешно создана!")
    print("\nДля использования в train.py:")
    print("  from models import create_model")
    print("  model = create_model(version='balanced')")
else:
    # При импорте создаём модель по умолчанию
    model = create_model(version='balanced')
    print("Модель создана (версия: balanced)")

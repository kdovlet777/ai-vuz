import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
import cv2

class SymbolRecognizerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание специальных символов")
        self.root.geometry("800x600")
        self.root.resizable(False, False)
        
        # Загрузка модели
        print("Загрузка модели...")
        try:
            self.model = load_model('best_model.h5')
            print("✓ Модель загружена успешно")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            self.model = None
        
        # Названия классов
        self.class_names = ['!', '?', '@', '#', '$']
        self.class_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
        
        # Параметры холста для рисования
        self.canvas_size = 280  # Размер холста для рисования
        self.brush_size = 20    # Размер кисти
        
        # Создание PIL изображения для рисования
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        
        # Флаг рисования
        self.is_drawing = False
        self.last_x = None
        self.last_y = None
        
        self.create_widgets()
    
    def create_widgets(self):
        # ========================================
        # ЗАГОЛОВОК
        # ========================================
        title_frame = tk.Frame(self.root, bg='#2C3E50', height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame,
            text="🎨 Распознавание специальных символов",
            font=('Arial', 18, 'bold'),
            bg='#2C3E50',
            fg='white'
        )
        title_label.pack(expand=True)
        
        # ========================================
        # ОСНОВНОЙ КОНТЕЙНЕР
        # ========================================
        main_frame = tk.Frame(self.root, bg='#ECF0F1')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # ========================================
        # ЛЕВАЯ ПАНЕЛЬ - ХОЛСТ ДЛЯ РИСОВАНИЯ
        # ========================================
        left_frame = tk.Frame(main_frame, bg='#ECF0F1')
        left_frame.pack(side=tk.LEFT, padx=(0, 20))
        
        # Инструкция
        instruction_label = tk.Label(
            left_frame,
            text="Нарисуйте символ:",
            font=('Arial', 12, 'bold'),
            bg='#ECF0F1'
        )
        instruction_label.pack(pady=(0, 10))
        
        # Холст для рисования
        canvas_container = tk.Frame(left_frame, bg='white', bd=2, relief=tk.SOLID)
        canvas_container.pack()
        
        self.canvas = tk.Canvas(
            canvas_container,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='black',
            cursor='pencil'
        )
        self.canvas.pack()
        
        # Привязка событий мыши
        self.canvas.bind('<Button-1>', self.start_drawing)
        self.canvas.bind('<B1-Motion>', self.draw_on_canvas)
        self.canvas.bind('<ButtonRelease-1>', self.stop_drawing)
        
        # Кнопки управления
        button_frame = tk.Frame(left_frame, bg='#ECF0F1')
        button_frame.pack(pady=20)
        
        self.predict_button = tk.Button(
            button_frame,
            text="🔍 Распознать",
            font=('Arial', 12, 'bold'),
            bg='#27AE60',
            fg='#000',
            padx=20,
            pady=10,
            cursor='hand2',
            command=self.predict_symbol
        )
        self.predict_button.pack(side=tk.LEFT, padx=5)
        
        clear_button = tk.Button(
            button_frame,
            text="🗑️ Очистить",
            font=('Arial', 12, 'bold'),
            bg='#E74C3C',
            fg='#000',
            padx=20,
            pady=10,
            cursor='hand2',
            command=self.clear_canvas
        )
        clear_button.pack(side=tk.LEFT, padx=5)
        
        # ========================================
        # ПРАВАЯ ПАНЕЛЬ - РЕЗУЛЬТАТЫ
        # ========================================
        right_frame = tk.Frame(main_frame, bg='#ECF0F1', width=350)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right_frame.pack_propagate(False)
        
        # Заголовок результатов
        results_label = tk.Label(
            right_frame,
            text="Результаты распознавания:",
            font=('Arial', 14, 'bold'),
            bg='#ECF0F1'
        )
        results_label.pack(pady=(0, 20))
        
        # Контейнер для шкал вероятностей
        self.prob_bars = []
        self.prob_labels = []
        
        for i, (class_name, color) in enumerate(zip(self.class_names, self.class_colors)):
            # Фрейм для каждого класса
            class_frame = tk.Frame(right_frame, bg='white', bd=1, relief=tk.SOLID)
            class_frame.pack(fill=tk.X, pady=5)
            
            # Заголовок класса
            header_frame = tk.Frame(class_frame, bg='white')
            header_frame.pack(fill=tk.X, padx=10, pady=(8, 5))
            
            symbol_label = tk.Label(
                header_frame,
                text=f"Символ: {class_name}",
                font=('Arial', 11, 'bold'),
                bg='white',
                fg="#000"
            )
            symbol_label.pack(side=tk.LEFT)
            
            prob_label = tk.Label(
                header_frame,
                text="0.0%",
                font=('Arial', 11, 'bold'),
                bg='white',
                fg=color
            )
            prob_label.pack(side=tk.RIGHT)
            self.prob_labels.append(prob_label)
            
            # Прогресс-бар
            progress_frame = tk.Frame(class_frame, bg='white')
            progress_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
            
            progress = ttk.Progressbar(
                progress_frame,
                length=300,
                mode='determinate',
                maximum=100
            )
            progress.pack()
            self.prob_bars.append(progress)
        
        # Стилизация прогресс-баров
        style = ttk.Style()
        style.theme_use('clam')
        style.configure(
            "TProgressbar",
            thickness=20,
            troughcolor='#E0E0E0',
            background='#3498DB'
        )
        
        # ========================================
        # ПОДСКАЗКА ВНИЗУ
        # ========================================
        hint_label = tk.Label(
            right_frame,
            text="💡 Подсказка: Рисуйте символ крупно\nв центре квадрата",
            font=('Arial', 9, 'italic'),
            bg='#ECF0F1',
            fg='#7F8C8D',
            justify=tk.CENTER
        )
        hint_label.pack(side=tk.BOTTOM, pady=10)
    
    def start_drawing(self, event):
        """Начало рисования"""
        self.is_drawing = True
        self.last_x = event.x
        self.last_y = event.y
    
    def draw_on_canvas(self, event):
        """Рисование на холсте"""
        if self.is_drawing and self.last_x and self.last_y:
            x, y = event.x, event.y
            
            # Рисуем на tkinter canvas
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                fill='white',
                width=self.brush_size,
                capstyle=tk.ROUND,
                smooth=True
            )
            
            # Рисуем на PIL изображении
            self.draw.line(
                [self.last_x, self.last_y, x, y],
                fill=255,
                width=self.brush_size
            )
            
            self.last_x = x
            self.last_y = y
    
    def stop_drawing(self, event):
        """Остановка рисования"""
        self.is_drawing = False
        self.last_x = None
        self.last_y = None
    
    def clear_canvas(self):
        """Очистка холста"""
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        
        # Сброс вероятностей
        for bar, label in zip(self.prob_bars, self.prob_labels):
            bar['value'] = 0
            label.config(text="0.0%")
    
    def preprocess_image(self):
        """Предобработка изображения для модели"""
        # Изменяем размер до 28x28
        img_resized = self.image.resize((28, 28), Image.LANCZOS)
        
        # Конвертируем в numpy array
        img_array = np.array(img_resized, dtype=np.float32)
        
        # Нормализация [0, 255] -> [0, 1]
        img_array = img_array / 255.0
        
        # Добавляем размерности для модели: (1, 28, 28, 1)
        img_array = img_array.reshape(1, 28, 28, 1)
        
        return img_array
    
    def predict_symbol(self):
        """Предсказание символа"""
        if self.model is None:
            self.show_error("Модель не загружена!")
            return
        
        try:
            # Предобработка изображения
            processed_image = self.preprocess_image()
            
            # Получение предсказания
            predictions = self.model.predict(processed_image, verbose=0)[0]
            
            # Обновление прогресс-баров и меток
            for i, (bar, label, prob) in enumerate(zip(self.prob_bars, self.prob_labels, predictions)):
                percentage = prob * 100
                bar['value'] = percentage
                label.config(text=f"{percentage:.1f}%")
                
                # Подсвечиваем самый вероятный класс
                if prob == max(predictions):
                    label.config(fg='#E74C3C', font=('Arial', 12, 'bold'))
                else:
                    label.config(fg=self.class_colors[i], font=('Arial', 11, 'bold'))
            
            # Определяем предсказанный класс
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class] * 100
            
            # Выводим результат в заголовок
            result_text = f"Предсказание: {self.class_names[predicted_class]} (уверенность: {confidence:.1f}%)"
            print(result_text)
            
        except Exception as e:
            self.show_error(f"Ошибка предсказания: {e}")
    
    def show_error(self, message):
        """Показ сообщения об ошибке"""
        error_window = tk.Toplevel(self.root)
        error_window.title("Ошибка")
        error_window.geometry("300x100")
        error_window.resizable(False, False)
        
        error_label = tk.Label(
            error_window,
            text=message,
            font=('Arial', 10),
            wraplength=250
        )
        error_label.pack(expand=True, pady=20)
        
        ok_button = tk.Button(
            error_window,
            text="OK",
            command=error_window.destroy,
            padx=20
        )
        ok_button.pack(pady=(0, 10))


def main():
    print("="*60)
    print("ЗАПУСК GUI ДЛЯ РАСПОЗНАВАНИЯ СИМВОЛОВ")
    print("="*60)
    
    root = tk.Tk()
    app = SymbolRecognizerGUI(root)
    
    print("\n✓ GUI запущен успешно")
    print("📝 Нарисуйте символ и нажмите 'Распознать'\n")
    
    root.mainloop()


if __name__ == "__main__":
    main()

import random

import cv2
import numpy as np
import os
import easyocr

def find_contours_of_cards(image):
    # Пороговая обработка
    T, thresh_img = cv2.threshold(image, 100, 255, cv2.THRESH_BINARY)

    # Создаем прямоугольное ядро (широкое, но низкое)
    kernel = np.ones((10,30), np.uint8)

    # Применяем дилатацию для расширения областей
    dilated = cv2.dilate(thresh_img, kernel, iterations=1)

    # Применяем эрозию для сжатия областей
    eroded = cv2.erode(dilated, kernel, iterations=1)

    # Находим контуры на обработанном изображении
    cnts, _ = cv2.findContours(eroded,
                              cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def group_contours_by_rows(contours, height_threshold=50, horizontal_threshold=30, merge_threshold=5):
    # Получаем координаты для каждого контура
    boxes = [cv2.boundingRect(cnt) for cnt in contours]

    # Сортируем контуры по y-координате
    boxes.sort(key=lambda x: x[1])

    # Группируем контуры по строкам
    rows = []
    if not boxes:
        return rows

    current_row = [boxes[0]]

    for box in boxes[1:]:
        if abs(box[1] - current_row[0][1]) < height_threshold:
            current_row.append(box)
        else:
            current_row.sort(key=lambda x: x[0])
            rows.append(current_row)
            current_row = [box]

    if current_row:
        current_row.sort(key=lambda x: x[0])
        rows.append(current_row)

    # Обновляем боксы для расширения до общих границ строки
    for i in range(len(rows)):
        row = rows[i]
        if not row:
            continue

        # Находим общие вертикальные границы для строки
        min_y = min(box[1] for box in row)
        max_y_plus_h = max(box[1] + box[3] for box in row)
        common_h = max_y_plus_h - min_y

        # Обновляем каждый бокс в строке
        updated_row = []
        for (x, _, w, _) in row:
            updated_box = (x, min_y, w, common_h)
            updated_row.append(updated_box)

        rows[i] = updated_row

    merged_rows = []
    for row in rows:
        if not row:
            continue

        # Сортируем по x-координате
        row.sort(key=lambda b: b[0])
        merged = []

        # Начальный контур
        current_x, current_y, current_w, current_h = row[0]
        current_right = current_x + current_w

        for box in row[1:]:
            x, y, w, h = box
            left = x

            # Проверяем пересечение/близость
            if (left - current_right < horizontal_threshold or
                    (x >= current_x and x + w <= current_x + current_w)):  # Вложенный контур

                # Объединяем координаты
                new_x = min(current_x, x)
                new_right = max(current_right, x + w)
                new_w = new_right - new_x
                new_h = max(current_h, h)

                current_x, current_w = new_x, new_w
                current_h = new_h
                current_right = new_right
            else:
                merged.append((current_x, current_y, current_w, current_h))
                current_x, current_y, current_w, current_h = box
                current_right = current_x + current_w

        merged.append((current_x, current_y, current_w, current_h))
        merged_rows.append(merged)

    # Повторная проверка для объединения близких контуров в строках
    final_merged_rows = []
    for row in merged_rows:
        if not row:
            continue

        row_sorted = sorted(row, key=lambda b: b[0])
        final_merged = []
        current_x, current_y, current_w, current_h = row_sorted[0]
        current_right = current_x + current_w

        for box in row_sorted[1:]:
            x, y, w, h = box
            left = x

            # Проверяем расстояние до следующего контура
            if left - current_right < merge_threshold:
                # Объединяем
                new_x = min(current_x, x)
                new_right = max(current_right, x + w)
                new_w = new_right - new_x
                new_h = max(current_h, h)

                current_x, current_w = new_x, new_w
                current_h = new_h
                current_right = new_right
            else:
                final_merged.append((current_x, current_y, current_w, current_h))
                current_x, current_y, current_w, current_h = box
                current_right = current_x + current_w

        final_merged.append((current_x, current_y, current_w, current_h))
        final_merged_rows.append(final_merged)

    return final_merged_rows

def create_output_directories(base_dir, num_rows):
    # Создаем базовую директорию, если её нет
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # Создаем директории для каждой строки
    for i in range(num_rows):
        row_dir = os.path.join(base_dir, f'row_{i+1}')
        if not os.path.exists(row_dir):
            os.makedirs(row_dir)


def draw_and_save_contours(image, rows, output_path):
    # Создаем копию изображения для рисования
    img_with_contours = image.copy()

    # Цвет контуров (BGR)
    color = (0, 255, 0)  # Зеленый
    thickness = 2  # Толщина линии

    # Рисуем все контуры
    for row in rows:
        for (x, y, w, h) in row:
            cv2.rectangle(img_with_contours,
                          (x, y),
                          (x + w, y + h),
                          color,
                          thickness)

    # Сохраняем результат
    cv2.imwrite(output_path, img_with_contours)
    print(f"Изображение с контурами сохранено: {output_path}")

def save_cell_images(image, rows, output_dir, padding=5):
    create_output_directories(output_dir, len(rows))
    height, width = image.shape[:2]

    for row_idx, row in enumerate(rows):
        row_dir = os.path.join(output_dir, f'row_{row_idx+1}')

        for cell_idx, box in enumerate(row):
            x, y, w, h = box
            # Добавляем отступы с проверкой границ изображения
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)
            # Вырезаем область с отступами
            cell_image = image[y1:y2, x1:x2]
            # Сохраняем изображение
            output_path = os.path.join(row_dir, f'cell_{cell_idx+1}.png')
            cv2.imwrite(output_path, cell_image)

def increase_contrast(image):
    # Преобразуем в оттенки серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


    # Применяем пороговую обработку
    _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    return binary

def recognize_text(output_dir, row_num=None, cell_num=None):
    """
    Распознает текст из сохраненных изображений.

    Args:
        output_dir (str): Директория с сохраненными изображениями
        row_num (int, optional): Номер строки для распознавания (начиная с 1)
        cell_num (int, optional): Номер ячейки для распознавания (начиная с 1)
    """
    reader = easyocr.Reader(['ru', 'en'])

    # Получаем список всех строк
    rows = sorted([d for d in os.listdir(output_dir) if d.startswith('row_')])

    # Если указан номер строки, обрабатываем только её
    if row_num is not None:
        row_dir = f'row_{row_num}'
        if row_dir not in rows:
            print(f"Строка {row_num} не найдена")
            return
        rows = [row_dir]

    for row in rows:
        row_path = os.path.join(output_dir, row)
        cells = sorted([f for f in os.listdir(row_path) if f.endswith('.png')])

        # Если указан номер ячейки, обрабатываем только её
        if cell_num is not None:
            cell_file = f'cell_{cell_num}.png'
            if cell_file not in cells:
                print(f"Ячейка {cell_num} не найдена в строке {row}")
                continue
            cells = [cell_file]

        print(f"\nСтрока {row}:")
        for cell in cells:
            cell_path = os.path.join(row_path, cell)
            # Читаем изображение
            cell_image = cv2.imread(cell_path)
            # Увеличиваем контрастность
            enhanced_image = increase_contrast(cell_image)

            scale_factor = 2
            new_width = int(enhanced_image.shape[1] * scale_factor)
            new_height = int(enhanced_image.shape[0] * scale_factor)

            # Методы интерполяции:
            # - cv2.INTER_LINEAR (быстро, но менее четко)
            # - cv2.INTER_CUBIC (лучше для увеличения)
            # - cv2.INTER_LANCZOS4 (самое высокое качество, но медленно)
            resized = cv2.resize(enhanced_image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

            kernel = np.array([[-1, -1, -1],
                               [-1, 9, -1],
                               [-1, -1, -1]])
            sharpened = cv2.filter2D(resized, -1, kernel)

            # Альтернативный вариант (GaussianBlur + вычитание)
            blurred = cv2.GaussianBlur(sharpened, (0, 0), 3)
            sharpened = cv2.addWeighted(sharpened, 1.5, blurred, -0.5, 0)
            cv2.imwrite(f"original{row_num}_{cell}.png", sharpened)
            # Распознаем текст
            results = reader.readtext(sharpened)
            # Выводим результат
            cell_text = ' '.join([text[1] for text in results]) if results else "Текст не распознан"
            print(f"{cell}: {cell_text}")

# Основной код
main_image = cv2.imread('images/Dota 2/image.png')
gray_main_image = cv2.cvtColor(main_image, cv2.COLOR_BGR2GRAY)
cv2.imwrite("images/Dota 2/grey.png", gray_main_image)
counters = find_contours_of_cards(gray_main_image)

# Группируем контуры по строкам
rows = group_contours_by_rows([cnt for cnt in counters])
debug_image = main_image.copy()
for i, row in enumerate(rows):
    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    for (x, y, w, h) in row:
        cv2.rectangle(debug_image, (x, y), (x+w, y+h), color, 2)

cv2.imwrite('images/Dota 2/debug_rows.png', debug_image)
output_contours_path = 'images/Dota 2/contours_output.png'
draw_and_save_contours(main_image, rows, output_contours_path)
# Создаем директорию для выходных данных и сохраняем изображения
output_directory = 'images/Dota 2/extracted_cells'
save_cell_images(main_image, rows, output_directory, padding=5)

print(f"Изображения сохранены в директории {output_directory}")

recognize_text(output_directory, row_num=4)

import os


def extract_prompts(filename):
    """
    Extracts prompts from a file in the Data folder.
    
    Args:
        filename (str): Name of the file in the Data folder
        
    Returns:
        list: Array of strings with prompts from the first to the last line of the file
    """
    # Получаем путь к файлу в папке Data
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Data')
    file_path = os.path.join(data_dir, filename)
    
    # Проверяем существование файла
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File '{filename}' not found in the Data folder")
    
    # Read the file and extract prompts
    prompts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Remove whitespace characters at the beginning and end of the line
            prompt = line.strip()
            # Add prompt to the array (even if the line is empty)
            prompts.append(prompt)
    
    return prompts


import os
import shutil
import re
from pathlib import Path
from audio_separator import Separator
from pydub import AudioSegment
import logging

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('audio_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Formatos de audio soportados
SUPPORTED_FORMATS = {'.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'}

def create_directories(input_dir, output_dir):
    """
    Crea los directorios necesarios si no existen.
    
    :param input_dir: Directorio de entrada
    :param output_dir: Directorio de salida
    :return: tupla con (backup_dir, vocals_dir, instrumental_dir)
    """
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Crear directorio backup dentro de input
    backup_dir = os.path.join(input_dir, 'backup')
    os.makedirs(backup_dir, exist_ok=True)
    
    # Crear subdirectorios en output para vocals e instrumental
    vocals_dir = os.path.join(output_dir, 'vocals')
    instrumental_dir = os.path.join(output_dir, 'instrumental')
    os.makedirs(vocals_dir, exist_ok=True)
    os.makedirs(instrumental_dir, exist_ok=True)
    
    return backup_dir, vocals_dir, instrumental_dir

def normalize_filename(filename):
    """
    Normaliza el nombre del archivo a minúsculas y reemplaza espacios por guiones bajos.
    Mantiene todos los demás caracteres tal como están.
    
    :param filename: Nombre del archivo original
    :return: Nombre del archivo normalizado
    """
    name, ext = os.path.splitext(filename)
    
    # Convertir a minúsculas
    name = name.lower()
    ext = ext.lower()
    
    # Reemplazar solo los espacios por guiones bajos
    name = name.replace(' ', '_')
    
    return f"{name}{ext}"

def rename_files_in_input(input_dir):
    """
    Renombra todos los archivos de audio en el directorio input a formato normalizado
    y en minúsculas.
    
    :param input_dir: Directorio de entrada
    :return: Diccionario con los cambios de nombres {nombre_original: nombre_nuevo}
    """
    backup_dir = os.path.join(input_dir, 'backup')
    renamed_files = {}
    
    # Obtener todos los archivos de audio (excluyendo backup)
    for file in os.listdir(input_dir):
        file_path = os.path.join(input_dir, file)
        
        # Saltar directorios
        if os.path.isdir(file_path):
            continue
        
        # Generar nuevo nombre normalizado y convertir a minúsculas
        new_filename = normalize_filename(file).lower()
        new_file_path = os.path.join(input_dir, new_filename)
        
        try:
            os.rename(file_path, new_file_path)
            renamed_files[file] = new_filename
            logger.info(f"📝 Renombrado: '{file}' → '{new_filename}'")
        except Exception as e:
            logger.error(f"✗ Error renombrando '{file}': {str(e)}")
    
    return renamed_files

def get_audio_files(input_dir):
    """
    Obtiene todos los archivos de audio de la carpeta input (excluyendo backup).
    
    :param input_dir: Directorio de entrada
    :return: Lista de rutas de archivos de audio
    """
    audio_files = []
    backup_dir = os.path.join(input_dir, 'backup')
    
    for file in os.listdir(input_dir):
        file_path = os.path.join(input_dir, file)
        
        # Saltar si es un directorio (incluyendo backup)
        if os.path.isdir(file_path):
            continue
            
        file_ext = Path(file).suffix.lower()
        if file_ext in SUPPORTED_FORMATS:
            audio_files.append(file_path)
    
    return audio_files

def remove_vocals(input_file, vocals_dir, instrumental_dir):
    """
    Procesa un archivo de audio separando la voz del instrumental.

    :param input_file: Ruta del archivo de audio de entrada.
    :param vocals_dir: Carpeta de salida para vocals.
    :param instrumental_dir: Carpeta de salida para instrumental.
    :return: True si el procesamiento fue exitoso, False en caso contrario
    """
    import tempfile
    import glob
    
    # Crear directorio temporal para el procesamiento
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Nombre base del archivo
            file_name = os.path.splitext(os.path.basename(input_file))[0]
            
            logger.info(f"Procesando: {os.path.basename(input_file)}")
            
            # Guardar directorio actual para restaurarlo después
            original_dir = os.getcwd()
            
            try:
                # Cambiar al directorio temporal para que los archivos se creen allí
                os.chdir(temp_dir)
                
                # Separar el audio usando el modelo UVR
                logger.info("Separando audio, esto puede tardar unos minutos...")
                separator = Separator(input_file, model_name='UVR-MDX-NET-Inst_Main')
                primary_stem_path, secondary_stem_path = separator.separate()  # primary = instrumental, secondary = vocales
                
                # Los archivos se crean en el directorio temporal, buscarlos
                if not primary_stem_path or not os.path.exists(primary_stem_path):
                    # Buscar archivos que contengan "Instrumental" o el nombre del modelo
                    instrumental_files = glob.glob("*instrumental*") + glob.glob("*Inst*Main*")
                    if instrumental_files:
                        primary_stem_path = instrumental_files[0]
                    else:
                        logger.error(f"Error: No se pudo encontrar el archivo instrumental para {os.path.basename(input_file)}")
                        return False
                
                if not secondary_stem_path or not os.path.exists(secondary_stem_path):
                    # Buscar archivos que contengan "vocals" o "voice"
                    vocals_files = glob.glob("*vocal*") + glob.glob("*voice*")
                    if vocals_files:
                        secondary_stem_path = vocals_files[0]
                    else:
                        logger.error(f"Error: No se pudo encontrar el archivo de vocals para {os.path.basename(input_file)}")
                        return False

                # Verificar que ambos archivos existen
                if not os.path.exists(primary_stem_path):
                    logger.error(f"Error: No se pudo crear el archivo instrumental para {os.path.basename(input_file)}")
                    return False
                    
                if not os.path.exists(secondary_stem_path):
                    logger.error(f"Error: No se pudo crear el archivo de vocals para {os.path.basename(input_file)}")
                    return False

                # Cargar ambos audios resultantes
                instrumental_audio = AudioSegment.from_wav(primary_stem_path)
                vocals_audio = AudioSegment.from_wav(secondary_stem_path)

                # Exportar el instrumental
                instrumental_output_path = os.path.join(instrumental_dir, f"{file_name}_instrumental.wav")
                instrumental_audio.export(instrumental_output_path, format="wav")
                logger.info(f"✓ Instrumental exportado en: {instrumental_output_path}")
                
                # Exportar las vocals
                vocals_output_path = os.path.join(vocals_dir, f"{file_name}_vocals.wav")
                vocals_audio.export(vocals_output_path, format="wav")
                logger.info(f"✓ Vocals exportado en: {vocals_output_path}")
                
                logger.info(f"✓ Separación completada exitosamente para: {os.path.basename(input_file)}")
                return True
                
            finally:
                # Restaurar directorio original
                os.chdir(original_dir)
                
        except Exception as e:
            logger.error(f"✗ Error procesando {os.path.basename(input_file)}: {str(e)}")
            return False
        
        # Los archivos temporales se eliminan automáticamente al salir del bloque with

def move_to_backup(input_file, backup_dir):
    """
    Mueve el archivo procesado exitosamente a la carpeta backup.
    
    :param input_file: Ruta del archivo original
    :param backup_dir: Directorio backup
    """
    try:
        filename = os.path.basename(input_file)
        backup_path = os.path.join(backup_dir, filename)
        
        # Si ya existe un archivo con el mismo nombre en backup, añadir sufijo numérico
        counter = 1
        original_backup_path = backup_path
        while os.path.exists(backup_path):
            name, ext = os.path.splitext(original_backup_path)
            backup_path = f"{name}_{counter}{ext}"
            counter += 1
        
        shutil.move(input_file, backup_path)
        logger.info(f"✓ Archivo movido a backup: {os.path.basename(backup_path)}")
        
    except Exception as e:
        logger.error(f"✗ Error moviendo {os.path.basename(input_file)} a backup: {str(e)}")

def process_all_songs(input_dir, output_dir):
    """
    Procesa todas las canciones en la carpeta input.
    
    :param input_dir: Directorio de entrada
    :param output_dir: Directorio de salida
    """
    # Crear directorios necesarios
    backup_dir, vocals_dir, instrumental_dir = create_directories(input_dir, output_dir)
    
    # Primero, renombrar todos los archivos a formato normalizado
    logger.info("=== NORMALIZANDO NOMBRES DE ARCHIVOS ===")
    renamed_files = rename_files_in_input(input_dir)
    
    if renamed_files:
        logger.info(f"✓ Se renombraron {len(renamed_files)} archivos")
        for old_name, new_name in renamed_files.items():
            logger.info(f"  • {old_name} → {new_name}")
    else:
        logger.info("✓ Todos los archivos ya tienen nombres normalizados")
    
    # Obtener archivos de audio (ahora ya normalizados)
    audio_files = get_audio_files(input_dir)
    
    if not audio_files:
        logger.warning(f"No se encontraron archivos de audio en {input_dir}")
        logger.info(f"Formatos soportados: {', '.join(SUPPORTED_FORMATS)}")
        return
    
    logger.info(f"\n=== INICIANDO PROCESAMIENTO ===")
    logger.info(f"Encontrados {len(audio_files)} archivos de audio para procesar")
    logger.info(f"Directorio vocals: {vocals_dir}")
    logger.info(f"Directorio instrumental: {instrumental_dir}")
    
    # Estadísticas
    successful = 0
    failed = 0
    
    # Procesar cada archivo
    for i, audio_file in enumerate(audio_files, 1):
        logger.info(f"\n--- Procesando archivo {i}/{len(audio_files)} ---")
        
        # Intentar procesar el archivo
        if remove_vocals(audio_file, vocals_dir, instrumental_dir):
            # Si el procesamiento fue exitoso, mover a backup
            move_to_backup(audio_file, backup_dir)
            successful += 1
        else:
            failed += 1
    
    # Resumen final
    logger.info(f"\n=== RESUMEN FINAL ===")
    logger.info(f"Total de archivos: {len(audio_files)}")
    logger.info(f"Procesados exitosamente: {successful}")
    logger.info(f"Errores: {failed}")
    
    if failed > 0:
        logger.warning(f"Hay {failed} archivos que no se pudieron procesar. Revisa los errores anteriores.")

def main():
    """
    Función principal del script.
    """
    # Configurar directorios
    base_dir = os.path.expanduser("~/Documents/musica")
    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")
    
    logger.info("=== INICIANDO PROCESAMIENTO POR LOTES ===")
    logger.info(f"Directorio de entrada: {input_dir}")
    logger.info(f"Directorio de salida: {output_dir}")
    
    # Verificar que el directorio input existe
    if not os.path.exists(input_dir):
        logger.error(f"El directorio {input_dir} no existe. Créalo y coloca los archivos de audio allí.")
        return
    
    # Procesar todos los archivos
    process_all_songs(input_dir, output_dir)
    
    logger.info("\n=== PROCESAMIENTO COMPLETADO ===")

if __name__ == "__main__":
    main()
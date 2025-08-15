import os
from audio_separator import Separator
from pydub import AudioSegment

def remove_vocals(input_file, output_dir):
    """
    Procesa un archivo de audio eliminando la voz completamente y exportando solo el instrumental.

    :param input_file: Ruta del archivo de audio de entrada (mp3).
    :param output_dir: Carpeta de salida.
    """
    # Nombre base del archivo
    file_name = os.path.splitext(os.path.basename(input_file))[0]

    # Crear carpeta de salida si no existe
    os.makedirs(output_dir, exist_ok=True)

    # Separar el audio usando el modelo UVR
    print("Separando audio, esto puede tardar unos minutos...")
    separator = Separator(input_file, model_name='UVR-MDX-NET-Inst_Main')
    primary_stem_path, _ = separator.separate()  # primary = instrumental, secondary = vocales

    # Cargar el audio instrumental resultante
    instrumental_audio = AudioSegment.from_wav(primary_stem_path)

    # Exportar solo el instrumental
    output_path = os.path.join(output_dir, f"{file_name}_instrumental.mp3")
    instrumental_audio.export(output_path, format="wav")
    print(f"Instrumental exportado en: {output_path}")

# Ejemplo de uso
if __name__ == "__main__":
    input_file = os.path.expanduser("~/Documents/musica/parranda12.mp3")
    output_dir = os.path.expanduser("~/Documents/musica/output")

    remove_vocals(input_file, output_dir)

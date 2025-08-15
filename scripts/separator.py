import os
import numpy as np
from audio_separator import Separator
from pydub import AudioSegment

def detect_coro_segments(audio, threshold=0.05, min_duration=1000):
    """
    Detecta segmentos de coro en el audio basado en la amplitud.

    :param audio: AudioSegment de pydub.
    :param threshold: Umbral de amplitud para considerar un coro.
    :param min_duration: Duración mínima de un coro en milisegundos.
    :return: Lista de intervalos donde se detectan coros.
    """
    samples = np.array(audio.get_array_of_samples())
    # Normalizar los valores de amplitud
    normalized_samples = samples / np.max(np.abs(samples))

    # Detectar picos
    coro_intervals = []
    start = None

    for i in range(len(normalized_samples)):
        if normalized_samples[i] > threshold:
            if start is None:
                start = i
        else:
            if start is not None:
                duration = (i - start) / audio.frame_rate * 1000  # Duración en milisegundos
                if duration >= min_duration:
                    coro_intervals.append({'start': start / audio.frame_rate, 'end': i / audio.frame_rate})
                start = None

    return coro_intervals

def create_karaoke_audio(input_file, output_dir):
    """
    Crea un archivo de karaoke a partir de un archivo de audio de entrada,
    manteniendo solo las partes de voz en los intervalos de coro detectados automáticamente.

    :param input_file: Ruta del archivo de audio de entrada.
    :param output_dir: Ruta de la carpeta donde se guardará el archivo de salida.
    """
    # Obtener el nombre del archivo sin la extensión
    file_name = os.path.splitext(os.path.basename(input_file))[0]

    # Crear la carpeta de salida si no existe
    os.makedirs(output_dir, exist_ok=True)

    # Inicializar el separador
    separator = Separator(input_file, model_name='UVR_MDXNET_KARA_2')

    # Iniciar la separación
    print("Iniciando la separación de audio...")
    primary_stem_path, secondary_stem_path = separator.separate()

    # Cargar el archivo de voz principal y el instrumental
    voice_audio = AudioSegment.from_wav(secondary_stem_path)  # Cargar la voz
    instrumental_audio = AudioSegment.from_wav(primary_stem_path)  # Cargar el instrumental

    # Crear una variable que contenga ambos audios
    combined_audio = voice_audio.overlay(instrumental_audio)  # Combinar voz e instrumental

    # Crear un audio final comenzando con el instrumental completo
    karaoke_audio = instrumental_audio

    # Detectar coros automáticamente
    coro_intervals = detect_coro_segments(combined_audio)

    # Procesar cada intervalo de coro
    for interval in coro_intervals:
        start_time = interval['start'] * 1000  # Convertir a milisegundos
        end_time = interval['end'] * 1000  # Convertir a milisegundos

        # Validar que los intervalos estén dentro del rango del audio
        if start_time < 0 or end_time > len(combined_audio):
            print(f"Intervalo {start_time} - {end_time} fuera de rango. Saltando.")
            continue

        # Extraer el segmento de voz en el intervalo
        voice_audio_segment = combined_audio[start_time:end_time]

        # Reemplazar la parte correspondiente en el audio final con la voz
        karaoke_audio = (
            karaoke_audio[:start_time] + voice_audio_segment + karaoke_audio[end_time:]
        )

    # Exportar el archivo final
    output_file_path = os.path.join(output_dir, f'{file_name}_karaoke.wav')
    karaoke_audio.export(output_file_path, format='wav')
    print(f'Archivo de karaoke guardado en: {output_file_path}')

# Ejemplo de uso
if __name__ == "__main__":
    input_file = os.path.expanduser("~/Documents/musica/Inolvidable.mp3")  # Ruta del archivo de entrada
    output_dir = os.path.expanduser("~/Documents/musica/output")  # Ruta de la carpeta de salida

    create_karaoke_audio(input_file, output_dir)
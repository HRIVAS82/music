#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para separar vocales del instrumental de una canción
Requiere: pip install librosa soundfile numpy scipy
"""

import librosa
import soundfile as sf
import numpy as np
from scipy import signal
import os
import argparse

class VocalSeparator:
    def __init__(self, input_file, output_dir=None):
        self.input_file = os.path.expanduser(input_file)
        self.output_dir = os.path.expanduser(output_dir) if output_dir else None
        self.y = None
        self.sr = None
        self.vocals = None
        self.instrumental = None
        
        # Crear directorio de salida si no existe
        if self.output_dir and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Directorio de salida creado: {self.output_dir}")
        
    def load_audio(self):
        """Cargar archivo de audio"""
        try:
            print(f"Cargando archivo: {self.input_file}")
            self.y, self.sr = librosa.load(self.input_file, sr=None, mono=False)
            
            # Si es mono, convertir a stereo duplicando el canal
            if len(self.y.shape) == 1:
                self.y = np.array([self.y, self.y])
                print("Audio mono convertido a stereo")
            
            print(f"Archivo cargado - Sample rate: {self.sr} Hz")
            print(f"Duración: {len(self.y[0])/self.sr:.2f} segundos")
            return True
            
        except Exception as e:
            print(f"Error al cargar el archivo: {e}")
            return False
    
    def center_channel_extraction(self):
        """Método 1: Extracción por canal central (substracción L-R)"""
        print("Aplicando extracción por canal central...")
        
        # Asegurar que tenemos stereo
        if len(self.y.shape) == 2 and self.y.shape[0] >= 2:
            left = self.y[0]
            right = self.y[1]
            
            # Instrumental = L - R (elimina el centro donde suelen estar las vocales)
            instrumental = (left - right) / 2
            
            # Vocales = (L + R) - (L - R) = 2R (aproximación)
            vocals = (left + right) / 2 - instrumental
            
            return vocals, instrumental
        else:
            print("El archivo no es stereo, no se puede aplicar este método")
            return None, None
    
    def spectral_subtraction(self):
        """Método 2: Substracción espectral avanzada"""
        print("Aplicando separación espectral...")
        
        # Convertir a mono si es stereo
        y_mono = librosa.to_mono(self.y)
        
        # Usar librosa para separación armónica/percusiva
        y_harmonic, y_percussive = librosa.effects.hpss(y_mono, margin=3.0)
        
        # Las vocales tienden a ser más armónicas
        vocals = y_harmonic
        
        # El instrumental combina ambos pero enfatiza lo percusivo
        instrumental = y_percussive + 0.3 * y_harmonic
        
        return vocals, instrumental
    
    def advanced_vocal_isolation(self):
        """Método 3: Aislamiento avanzado usando múltiples técnicas"""
        print("Aplicando método avanzado de separación...")
        
        if len(self.y.shape) == 2 and self.y.shape[0] >= 2:
            left = self.y[0]
            right = self.y[1]
            
            # 1. Separación básica L-R
            basic_instrumental = (left - right)
            
            # 2. Filtro de frecuencias vocales (aprox 80Hz - 4kHz)
            # Crear filtro pasa-banda para vocales
            nyquist = self.sr // 2
            low_freq = 80 / nyquist
            high_freq = 4000 / nyquist
            
            b, a = signal.butter(4, [low_freq, high_freq], btype='band')
            
            # Aplicar filtro
            left_filtered = signal.filtfilt(b, a, left)
            right_filtered = signal.filtfilt(b, a, right)
            
            # 3. Combinar técnicas
            # Instrumental mejorado
            instrumental = basic_instrumental * 0.7
            
            # Reducir más las frecuencias vocales del instrumental
            vocal_band = (left_filtered + right_filtered) / 2
            instrumental = instrumental - 0.3 * vocal_band
            
            # Normalizar
            instrumental = instrumental / np.max(np.abs(instrumental))
            
            # Vocales (diferencia del original menos el instrumental)
            mono_original = (left + right) / 2
            vocals = mono_original - 0.8 * instrumental
            
            return vocals, instrumental
        else:
            # Fallback para mono
            return self.spectral_subtraction()
    
    def enhance_instrumental(self, instrumental):
        """Mejorar la calidad del instrumental"""
        print("Mejorando calidad del instrumental...")
        
        # Aplicar compresión suave
        threshold = 0.1
        ratio = 4.0
        
        # Compresión simple
        compressed = np.where(
            np.abs(instrumental) > threshold,
            threshold + (np.abs(instrumental) - threshold) / ratio * np.sign(instrumental),
            instrumental
        )
        
        # Normalizar
        enhanced = compressed / np.max(np.abs(compressed)) * 0.95
        
        return enhanced
    
    def process_all_methods(self):
        """Procesar con todos los métodos disponibles"""
        if not self.load_audio():
            return False
        
        # Método 1: Canal central
        vocals1, instrumental1 = self.center_channel_extraction()
        
        # Método 2: Espectral
        vocals2, instrumental2 = self.spectral_subtraction()
        
        # Método 3: Avanzado
        vocals3, instrumental3 = self.advanced_vocal_isolation()
        
        # Determinar nombres de archivo de salida
        input_filename = os.path.basename(self.input_file)
        base_name = os.path.splitext(input_filename)[0]
        
        if self.output_dir:
            output_base = os.path.join(self.output_dir, base_name)
        else:
            output_base = os.path.splitext(self.input_file)[0]
        
        # Método 1
        if instrumental1 is not None:
            enhanced1 = self.enhance_instrumental(instrumental1)
            sf.write(f"{output_base}_karaoke_method1.wav", enhanced1, self.sr)
            sf.write(f"{output_base}_vocals_method1.wav", vocals1, self.sr)
        
        # Método 2
        if instrumental2 is not None:
            enhanced2 = self.enhance_instrumental(instrumental2)
            sf.write(f"{output_base}_karaoke_method2.wav", enhanced2, self.sr)
            sf.write(f"{output_base}_vocals_method2.wav", vocals2, self.sr)
        
        # Método 3 (recomendado)
        if instrumental3 is not None:
            enhanced3 = self.enhance_instrumental(instrumental3)
            sf.write(f"{output_base}_karaoke_BEST.wav", enhanced3, self.sr)
            sf.write(f"{output_base}_vocals_BEST.wav", vocals3, self.sr)
        
        print("\n" + "="*50)
        print("PROCESAMIENTO COMPLETADO")
        print("="*50)
        print("Archivos generados en:", self.output_dir if self.output_dir else "mismo directorio")
        if instrumental1 is not None:
            print(f"• {base_name}_karaoke_method1.wav (Método canal central)")
        if instrumental2 is not None:
            print(f"• {base_name}_karaoke_method2.wav (Método espectral)")
        if instrumental3 is not None:
            print(f"• {base_name}_karaoke_BEST.wav (Método avanzado - RECOMENDADO)")
        
        print("\nRECOMENDACIÓN:")
        print("- Prueba primero el archivo '_BEST.wav'")
        print("- Si no funciona bien, prueba los otros métodos")
        print("- La calidad depende de la mezcla original de la canción")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='Separar vocales del instrumental')
    parser.add_argument('archivo', help='Archivo de audio de entrada')
    parser.add_argument('--output', '-o', help='Directorio de salida')
    parser.add_argument('--metodo', choices=[1, 2, 3, 'todos'], default='todos',
                       help='Método a usar (1: canal central, 2: espectral, 3: avanzado, todos: todos los métodos)')
    
    args = parser.parse_args()
    
    input_file = os.path.expanduser(args.archivo)
    if not os.path.exists(input_file):
        print(f"Error: El archivo '{input_file}' no existe")
        return
    
    separator = VocalSeparator(input_file, args.output)
    
    if args.metodo == 'todos':
        separator.process_all_methods()
    else:
        separator.load_audio()
        
        input_filename = os.path.basename(input_file)
        base_name = os.path.splitext(input_filename)[0]
        
        if separator.output_dir:
            output_base = os.path.join(separator.output_dir, base_name)
        else:
            output_base = os.path.splitext(input_file)[0]
        
        if args.metodo == 1:
            vocals, instrumental = separator.center_channel_extraction()
        elif args.metodo == 2:
            vocals, instrumental = separator.spectral_subtraction()
        else:  # metodo == 3
            vocals, instrumental = separator.advanced_vocal_isolation()
        
        if instrumental is not None:
            enhanced = separator.enhance_instrumental(instrumental)
            sf.write(f"{output_base}_karaoke.wav", enhanced, separator.sr)
            sf.write(f"{output_base}_vocals.wav", vocals, separator.sr)
            print(f"Archivos generados: {output_base}_karaoke.wav y {output_base}_vocals.wav")

if __name__ == "__main__":
    print("="*60)
    print("           DESVOCALIZADOR DE CANCIONES")
    print("="*60)
    print("Este script separa las vocales del instrumental")
    print("Formatos soportados: WAV, MP3, FLAC, M4A, etc.")
    print("="*60)
    
    # Si no hay argumentos, usar rutas predefinidas
    import sys
    if len(sys.argv) == 1:
        print("\nUsando configuración predefinida:")
        input_file = "~/Documents/musica/mix_la_cadena_se_rompio.mp3"
        output_dir = "~/Documents/musica/output"
        
        print(f"Archivo de entrada: {input_file}")
        print(f"Directorio de salida: {output_dir}")
        
        # Expandir rutas
        input_path = os.path.expanduser(input_file)
        output_path = os.path.expanduser(output_dir)
        
        if os.path.exists(input_path):
            separator = VocalSeparator(input_path, output_path)
            separator.process_all_methods()
        else:
            print(f"Error: El archivo '{input_path}' no existe")
            print("Cambiando a modo interactivo...")
            archivo = input("\nIngresa la ruta del archivo de audio: ").strip('"')
            output = input("Directorio de salida (Enter para mismo directorio): ").strip('"')
            
            if os.path.exists(archivo):
                separator = VocalSeparator(archivo, output if output else None)
                separator.process_all_methods()
            else:
                print(f"Error: El archivo '{archivo}' no existe")
    else:
        main()
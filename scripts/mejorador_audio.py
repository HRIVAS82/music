#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para mejorar pistas instrumentales y eliminar ruido de fondo
Requiere: pip install librosa soundfile numpy scipy noisereduce
"""

import librosa
import soundfile as sf
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter
import noisereduce as nr
import os
import argparse

class AudioEnhancer:
    def __init__(self, input_file, output_dir=None):
        self.input_file = os.path.expanduser(input_file)
        self.output_dir = os.path.expanduser(output_dir) if output_dir else None
        self.y = None
        self.sr = None
        
        # Crear directorio de salida si no existe
        if self.output_dir and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Directorio de salida creado: {self.output_dir}")
    
    def load_audio(self):
        """Cargar archivo de audio"""
        try:
            print(f"Cargando archivo: {self.input_file}")
            self.y, self.sr = librosa.load(self.input_file, sr=None, mono=False)
            
            print(f"Archivo cargado - Sample rate: {self.sr} Hz")
            print(f"Duración: {len(self.y) if len(self.y.shape) == 1 else len(self.y[0])}/{self.sr:.2f} segundos")
            print(f"Canales: {'Mono' if len(self.y.shape) == 1 else 'Stereo'}")
            return True
            
        except Exception as e:
            print(f"Error al cargar el archivo: {e}")
            return False
    
    def noise_reduction(self, audio, stationary=True):
        """Reducción de ruido avanzada"""
        print("Aplicando reducción de ruido...")
        
        try:
            # Convertir a formato correcto si es necesario
            if len(audio.shape) == 2:
                # Stereo - procesar cada canal por separado
                left_clean = nr.reduce_noise(
                    y=audio[0], 
                    sr=self.sr,
                    stationary=stationary,
                    prop_decrease=0.7,  # Reducir agresividad
                    n_fft=2048
                )
                right_clean = nr.reduce_noise(
                    y=audio[1], 
                    sr=self.sr,
                    stationary=stationary,
                    prop_decrease=0.7,
                    n_fft=2048
                )
                return np.array([left_clean, right_clean])
            else:
                # Mono
                return nr.reduce_noise(
                    y=audio, 
                    sr=self.sr,
                    stationary=stationary,
                    prop_decrease=0.7,
                    n_fft=2048
                )
        except Exception as e:
            print(f"Error en reducción de ruido: {e}")
            print("Continuando sin reducción de ruido avanzada...")
            return audio
    
    def spectral_gate(self, audio, threshold_db=-30):
        """Puerta espectral para eliminar ruido de fondo"""
        print("Aplicando puerta espectral...")
        
        try:
            if len(audio.shape) == 2:
                # Procesar stereo
                result = np.zeros_like(audio)
                for i, channel in enumerate(audio):
                    # Convertir a espectrograma
                    stft = librosa.stft(channel, hop_length=512, n_fft=2048)
                    magnitude, phase = np.abs(stft), np.angle(stft)
                    
                    # Aplicar threshold
                    magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)
                    mask = magnitude_db > threshold_db
                    
                    # Suavizar la máscara para evitar artifacts
                    mask_smooth = mask.astype(np.float32)
                    for freq_bin in range(mask.shape[0]):
                        mask_smooth[freq_bin] = median_filter(mask_smooth[freq_bin], size=3)
                    
                    # Aplicar máscara suave con transición gradual
                    mask_smooth = np.clip(mask_smooth, 0.1, 1.0)  # Mínimo 10% de señal
                    magnitude_gated = magnitude * mask_smooth
                    
                    # Reconstruir con parámetros consistentes
                    stft_gated = magnitude_gated * np.exp(1j * phase)
                    result[i] = librosa.istft(stft_gated, hop_length=512, n_fft=2048, length=len(channel))
                
                return result
            else:
                # Procesar mono
                stft = librosa.stft(audio, hop_length=512, n_fft=2048)
                magnitude, phase = np.abs(stft), np.angle(stft)
                
                magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)
                mask = magnitude_db > threshold_db
                
                # Suavizar máscara
                mask_smooth = mask.astype(np.float32)
                for freq_bin in range(mask.shape[0]):
                    mask_smooth[freq_bin] = median_filter(mask_smooth[freq_bin], size=3)
                
                # Aplicar máscara suave
                mask_smooth = np.clip(mask_smooth, 0.1, 1.0)
                magnitude_gated = magnitude * mask_smooth
                stft_gated = magnitude_gated * np.exp(1j * phase)
                
                return librosa.istft(stft_gated, hop_length=512, n_fft=2048, length=len(audio))
                
        except Exception as e:
            print(f"Error en puerta espectral: {e}")
            print("Usando método alternativo de reducción de ruido...")
            return self.simple_noise_gate(audio, threshold_db)
    
    def simple_noise_gate(self, audio, threshold_db=-30):
        """Método alternativo simple para reducción de ruido"""
        # Convertir threshold de dB a amplitud
        threshold_amp = 10 ** (threshold_db / 20)
        
        if len(audio.shape) == 2:
            # Stereo
            result = np.zeros_like(audio)
            for i, channel in enumerate(audio):
                # Aplicar gate simple basado en amplitud RMS
                window_size = 1024
                gated = np.zeros_like(channel)
                
                for start in range(0, len(channel) - window_size, window_size // 4):
                    end = start + window_size
                    window = channel[start:end]
                    rms = np.sqrt(np.mean(window**2))
                    
                    if rms > threshold_amp:
                        gated[start:end] = window
                    else:
                        # Atenuar en lugar de silenciar completamente
                        gated[start:end] = window * 0.1
                
                result[i] = gated
            return result
        else:
            # Mono
            window_size = 1024
            gated = np.zeros_like(audio)
            
            for start in range(0, len(audio) - window_size, window_size // 4):
                end = start + window_size
                window = audio[start:end]
                rms = np.sqrt(np.mean(window**2))
                
                if rms > threshold_amp:
                    gated[start:end] = window
                else:
                    gated[start:end] = window * 0.1
            
            return gated
    
    def enhance_dynamics(self, audio):
        """Mejorar dinámicas con compresión y expansión"""
        print("Mejorando dinámicas...")
        
        def process_channel(channel):
            # Parámetros de compresión/expansión
            threshold_compress = 0.7
            ratio_compress = 3.0
            threshold_expand = 0.05
            ratio_expand = 2.0
            
            # Compresión suave para picos
            compressed = np.where(
                np.abs(channel) > threshold_compress,
                threshold_compress + (np.abs(channel) - threshold_compress) / ratio_compress * np.sign(channel),
                channel
            )
            
            # Expansión para señales débiles (reduce ruido residual)
            expanded = np.where(
                np.abs(compressed) < threshold_expand,
                compressed / ratio_expand,
                compressed
            )
            
            return expanded
        
        if len(audio.shape) == 2:
            return np.array([process_channel(audio[0]), process_channel(audio[1])])
        else:
            return process_channel(audio)
    
    def frequency_enhancement(self, audio):
        """Realce de frecuencias específicas para instrumentales"""
        print("Aplicando realce de frecuencias...")
        
        def process_channel(channel):
            # Diseñar filtros para diferentes bandas
            nyquist = self.sr // 2
            
            # Realce de graves (60-200 Hz) - fundamento de instrumentos
            low_freq = [60 / nyquist, 200 / nyquist]
            b_low, a_low = signal.butter(2, low_freq, btype='band')
            bass_enhanced = signal.filtfilt(b_low, a_low, channel) * 0.3
            
            # Realce de medios (800-3000 Hz) - presencia instrumental
            mid_freq = [800 / nyquist, 3000 / nyquist]
            b_mid, a_mid = signal.butter(2, mid_freq, btype='band')
            mid_enhanced = signal.filtfilt(b_mid, a_mid, channel) * 0.2
            
            # Realce de agudos (5000-12000 Hz) - brillo y claridad
            high_freq = [5000 / nyquist, min(12000 / nyquist, 0.99)]
            b_high, a_high = signal.butter(2, high_freq, btype='band')
            treble_enhanced = signal.filtfilt(b_high, a_high, channel) * 0.15
            
            # Combinar con señal original
            enhanced = channel + bass_enhanced + mid_enhanced + treble_enhanced
            
            return enhanced
        
        if len(audio.shape) == 2:
            return np.array([process_channel(audio[0]), process_channel(audio[1])])
        else:
            return process_channel(audio)
    
    def stereo_enhancement(self, audio):
        """Mejorar imagen stereo"""
        if len(audio.shape) != 2:
            return audio
        
        print("Mejorando imagen stereo...")
        
        left, right = audio[0], audio[1]
        
        # Calcular componentes Mid/Side
        mid = (left + right) / 2
        side = (left - right) / 2
        
        # Realzar ligeramente los lados para más amplitud stereo
        side_enhanced = side * 1.2
        
        # Limitar para evitar distorsión
        side_enhanced = np.tanh(side_enhanced * 2) / 2
        
        # Reconstruir L/R
        left_enhanced = mid + side_enhanced
        right_enhanced = mid - side_enhanced
        
        return np.array([left_enhanced, right_enhanced])
    
    def normalize_and_limit(self, audio, target_lufs=-14):
        """Normalización y limitación final"""
        print("Aplicando normalización y limitación...")
        
        # Normalizar a un nivel específico
        if len(audio.shape) == 2:
            peak = np.max(np.abs(audio))
        else:
            peak = np.max(np.abs(audio))
        
        # Normalizar dejando headroom para el limiter
        normalized = audio / peak * 0.95
        
        # Limitador suave
        def soft_limiter(x, threshold=0.95):
            return np.tanh(x / threshold) * threshold
        
        limited = soft_limiter(normalized)
        
        return limited
    
    def remove_clicks_pops(self, audio):
        """Eliminar clicks y pops"""
        print("Eliminando clicks y pops...")
        
        def process_channel(channel):
            # Detectar y suavizar cambios abruptos
            diff = np.diff(channel)
            threshold = np.std(diff) * 5
            
            # Encontrar clicks (cambios muy abruptos)
            click_indices = np.where(np.abs(diff) > threshold)[0]
            
            # Suavizar clicks
            result = channel.copy()
            for idx in click_indices:
                if 0 < idx < len(result) - 1:
                    # Interpolación simple
                    result[idx] = (result[idx-1] + result[idx+1]) / 2
            
            return result
        
        if len(audio.shape) == 2:
            return np.array([process_channel(audio[0]), process_channel(audio[1])])
        else:
            return process_channel(audio)
    
    def enhance_audio_complete(self, preset="balanced"):
        """Procesamiento completo con diferentes presets"""
        if not self.load_audio():
            return False
        
        print(f"\n{'='*50}")
        print(f"MEJORANDO AUDIO - PRESET: {preset.upper()}")
        print(f"{'='*50}")
        
        audio = self.y.copy()
        
        # 1. Eliminar clicks y pops
        audio = self.remove_clicks_pops(audio)
        
        # 2. Reducción de ruido (ajustable por preset)
        if preset == "aggressive":
            audio = self.noise_reduction(audio, stationary=True)
            audio = self.spectral_gate(audio, threshold_db=-20)
        elif preset == "balanced":
            audio = self.noise_reduction(audio, stationary=False)
            audio = self.spectral_gate(audio, threshold_db=-25)
        else:  # gentle
            audio = self.noise_reduction(audio, stationary=False)
            audio = self.spectral_gate(audio, threshold_db=-30)
        
        # 3. Realce de frecuencias
        audio = self.frequency_enhancement(audio)
        
        # 4. Mejorar dinámicas
        audio = self.enhance_dynamics(audio)
        
        # 5. Mejorar stereo (si aplica)
        if len(audio.shape) == 2:
            audio = self.stereo_enhancement(audio)
        
        # 6. Normalización y limitación final
        audio = self.normalize_and_limit(audio)
        
        return audio
    
    def process_with_presets(self):
        """Procesar con múltiples presets"""
        presets = ["gentle", "balanced", "aggressive"]
        
        input_filename = os.path.basename(self.input_file)
        base_name = os.path.splitext(input_filename)[0]
        
        if self.output_dir:
            output_base = os.path.join(self.output_dir, base_name)
        else:
            output_base = os.path.splitext(self.input_file)[0]
        
        results = {}
        
        for preset in presets:
            print(f"\n🎵 Procesando con preset: {preset}")
            enhanced_audio = self.enhance_audio_complete(preset)
            
            if enhanced_audio is not None:
                output_file = f"{output_base}_enhanced_{preset}.wav"
                sf.write(output_file, enhanced_audio.T if len(enhanced_audio.shape) == 2 else enhanced_audio, self.sr)
                results[preset] = output_file
                print(f"✅ Guardado: {output_file}")
        
        print(f"\n{'='*60}")
        print("PROCESAMIENTO COMPLETADO")
        print(f"{'='*60}")
        print("Archivos generados:")
        for preset, file in results.items():
            description = {
                "gentle": "Procesamiento suave - preserva carácter original",
                "balanced": "Procesamiento equilibrado - RECOMENDADO",
                "aggressive": "Procesamiento intensivo - máxima limpieza"
            }
            print(f"• {os.path.basename(file)} - {description[preset]}")
        
        print(f"\nDirectorio: {self.output_dir if self.output_dir else 'mismo directorio'}")
        print("\nRECOMENDACIÓN:")
        print("- Prueba primero la versión 'balanced'")
        print("- Si tiene mucho ruido, usa 'aggressive'")
        print("- Si quieres preservar el sonido original, usa 'gentle'")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='Mejorar pistas instrumentales y eliminar ruido')
    parser.add_argument('archivo', help='Archivo de audio de entrada')
    parser.add_argument('--output', '-o', help='Directorio de salida')
    parser.add_argument('--preset', choices=['gentle', 'balanced', 'aggressive', 'todos'], 
                       default='todos', help='Preset de procesamiento')
    
    args = parser.parse_args()
    
    input_file = os.path.expanduser(args.archivo)
    if not os.path.exists(input_file):
        print(f"Error: El archivo '{input_file}' no existe")
        return
    
    enhancer = AudioEnhancer(input_file, args.output)
    
    if args.preset == 'todos':
        enhancer.process_with_presets()
    else:
        enhanced = enhancer.enhance_audio_complete(args.preset)
        if enhanced is not None:
            input_filename = os.path.basename(input_file)
            base_name = os.path.splitext(input_filename)[0]
            
            if enhancer.output_dir:
                output_file = os.path.join(enhancer.output_dir, f"{base_name}_enhanced_{args.preset}.wav")
            else:
                output_file = f"{os.path.splitext(input_file)[0]}_enhanced_{args.preset}.wav"
            
            sf.write(output_file, enhanced.T if len(enhanced.shape) == 2 else enhanced, enhancer.sr)
            print(f"Archivo mejorado guardado: {output_file}")

if __name__ == "__main__":
    print("="*70)
    print("           MEJORADOR DE PISTAS INSTRUMENTALES")
    print("="*70)
    print("Elimina ruido de fondo y mejora la calidad de audio")
    print("Especialmente diseñado para pistas instrumentales/karaoke")
    print("="*70)
    
    # Si no hay argumentos, usar configuración predefinida
    import sys
    if len(sys.argv) == 1:
        print("\nUsando configuración predefinida:")
        input_file = "~/Documents/musica/output/parranda12_instrumental_main.wav"
        output_dir = "~/Documents/musica/output"
        
        print(f"Archivo de entrada: {input_file}")
        print(f"Directorio de salida: {output_dir}")
        
        # Expandir rutas
        input_path = os.path.expanduser(input_file)
        output_path = os.path.expanduser(output_dir)
        
        if os.path.exists(input_path):
            enhancer = AudioEnhancer(input_path, output_path)
            enhancer.process_with_presets()
        else:
            print(f"Error: El archivo '{input_path}' no existe")
            print("Cambiando a modo interactivo...")
            archivo = input("\nIngresa la ruta del archivo de audio: ").strip('"')
            output = input("Directorio de salida (Enter para mismo directorio): ").strip('"')
            
            if os.path.exists(archivo):
                enhancer = AudioEnhancer(archivo, output if output else None)
                enhancer.process_with_presets()
            else:
                print(f"Error: El archivo '{archivo}' no existe")
    else:
        main()
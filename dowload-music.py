#!/usr/bin/env python3
"""
Script para descargar música de YouTube en formato MP3
Requiere: pip install yt-dlp
"""

import os
import sys
from pathlib import Path
import yt_dlp
from urllib.parse import urlparse

def crear_carpeta_destino():
    """Crea la carpeta de destino si no existe"""
    carpeta_destino = Path.home() / "Documents" / "musica" / "input"
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    return carpeta_destino

def validar_url_youtube(url):
    """Valida si una URL es de YouTube"""
    dominios_validos = ['youtube.com', 'youtu.be', 'm.youtube.com', 'www.youtube.com']
    try:
        parsed_url = urlparse(url.strip())
        return any(dominio in parsed_url.netloc for dominio in dominios_validos)
    except:
        return False

def leer_enlaces_archivo(archivo_path):
    """Lee los enlaces del archivo de texto"""
    try:
        with open(archivo_path, 'r', encoding='utf-8') as archivo:
            enlaces = [linea.strip() for linea in archivo.readlines() 
                      if linea.strip() and validar_url_youtube(linea.strip())]
        return enlaces
    except FileNotFoundError:
        print(f"❌ Error: No se pudo encontrar el archivo '{archivo_path}'")
        return []
    except Exception as e:
        print(f"❌ Error al leer el archivo: {e}")
        return []

def configurar_yt_dlp(carpeta_destino):
    """Configura las opciones de yt-dlp"""
    return {
        'format': 'bestaudio/best',
        'extractaudio': True,
        'audioformat': 'mp3',
        'audioquality': '192',
        'outtmpl': str(carpeta_destino / '%(title)s.%(ext)s'),
        'restrictfilenames': True,
        'noplaylist': True,
        'embed_subtitles': False,
        'writesubtitles': False,
        'writeautomaticsub': False,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }

def descargar_cancion(url, ydl_opts, numero, total):
    """Descarga una canción individual"""
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Obtener información del video
            info = ydl.extract_info(url, download=False)
            titulo = info.get('title', 'Título desconocido')
            duracion = info.get('duration', 0)
            
            print(f"📥 [{numero}/{total}] Descargando: {titulo}")
            if duracion:
                minutos, segundos = divmod(duracion, 60)
                print(f"    ⏱️  Duración: {int(minutos):02d}:{int(segundos):02d}")
            
            # Descargar
            ydl.download([url])
            print(f"✅ [{numero}/{total}] Completado: {titulo}")
            return True
            
    except Exception as e:
        print(f"❌ [{numero}/{total}] Error al descargar {url}: {str(e)}")
        return False

def main():
    print("🎵 Descargador de Música de YouTube a MP3")
    print("=" * 50) 
    
    archivo_enlaces = "enlaces.txt"
    
    # Crear carpeta de destino
    print("📁 Creando carpeta de destino...")
    carpeta_destino = crear_carpeta_destino()
    print(f"📁 Carpeta de destino: {carpeta_destino}")
    
    # Leer enlaces del archivo
    print(f"📖 Leyendo enlaces desde: {archivo_enlaces}")
    enlaces = leer_enlaces_archivo(archivo_enlaces)
    
    if not enlaces:
        print("❌ No se encontraron enlaces válidos de YouTube en el archivo")
        sys.exit(1)
    
    print(f"✅ Se encontraron {len(enlaces)} enlaces válidos")
    
    # Configurar yt-dlp
    ydl_opts = configurar_yt_dlp(carpeta_destino)
    
    # Descargar canciones
    print("\n🚀 Iniciando descargas...")
    print("-" * 50)
    
    exitosos = 0
    fallidos = 0
    
    for i, url in enumerate(enlaces, 1):
        if descargar_cancion(url, ydl_opts, i, len(enlaces)):
            exitosos += 1
        else:
            fallidos += 1
        print()  # Línea en blanco entre descargas
    
    # Resumen final
    print("=" * 50)
    print("📊 RESUMEN DE DESCARGAS")
    print(f"✅ Exitosas: {exitosos}")
    print(f"❌ Fallidas: {fallidos}")
    print(f"📁 Ubicación: {carpeta_destino}")
    print("=" * 50)

if __name__ == "__main__":
    main()
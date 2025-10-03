from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
from scipy.io import wavfile
from scipy.fft import fft, fftfreq
import io
import base64
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Папканы жасау
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'wav'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class AudioSteganographyDetector:
    def __init__(self, audio_data, sample_rate):
        self.audio_data = audio_data
        self.sample_rate = sample_rate
        self.duration = len(audio_data) / sample_rate

    def lsb_analysis(self):
        """LSB талдауы"""
        lsb_data = self.audio_data & 1
        zeros = np.sum(lsb_data == 0)
        ones = np.sum(lsb_data == 1)
        total = len(lsb_data)

        zero_ratio = zeros / total
        one_ratio = ones / total

        expected = total / 2
        chi_square = ((zeros - expected) ** 2 + (ones - expected) ** 2) / expected

        if abs(zero_ratio - 0.5) > 0.05:
            suspicion_level = "HIGH"
            message = "⚠️ КҮДІКТІ: LSB таралуы қалыпты емес!"
        elif chi_square > 10:
            suspicion_level = "MEDIUM"
            message = "⚠️ ЕСКЕРТУ: Chi-square мәні жоғары"
        else:
            suspicion_level = "LOW"
            message = "✓ LSB таралуы қалыпты"

        return {
            'zero_ratio': float(zero_ratio),
            'one_ratio': float(one_ratio),
            'chi_square': float(chi_square),
            'suspicion_level': suspicion_level,
            'message': message
        }

    def spectral_analysis(self):
        """Спектралды талдау"""
        fft_data = fft(self.audio_data)
        freqs = fftfreq(len(self.audio_data), 1 / self.sample_rate)

        positive_freqs = freqs[:len(freqs) // 2]
        magnitude = np.abs(fft_data[:len(fft_data) // 2])

        high_freq_threshold = self.sample_rate / 4
        high_freq_mask = positive_freqs > high_freq_threshold
        high_freq_energy = np.sum(magnitude[high_freq_mask] ** 2)
        total_energy = np.sum(magnitude ** 2)

        high_freq_ratio = high_freq_energy / total_energy

        if high_freq_ratio > 0.15:
            suspicion = True
            message = "⚠️ КҮДІКТІ: Жоғары жиіліктерде аномалия бар!"
        else:
            suspicion = False
            message = "✓ Спектр қалыпты"

        return {
            'high_freq_ratio': float(high_freq_ratio),
            'suspicion': suspicion,
            'message': message,
            'freqs': positive_freqs[:1000].tolist(),
            'magnitude': magnitude[:1000].tolist()
        }

    def statistical_analysis(self):
        """Статистикалық талдау"""
        mean = np.mean(self.audio_data)
        std = np.std(self.audio_data)
        variance = np.var(self.audio_data)

        hist, _ = np.histogram(self.audio_data, bins=256)
        hist = hist / len(self.audio_data)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))

        if entropy > 7.5:
            suspicion = True
            message = "⚠️ ЕСКЕРТУ: Жоғары энтропия - жасырын деректер болуы мүмкін"
        else:
            suspicion = False
            message = "✓ Энтропия қалыпты деңгейде"

        return {
            'mean': float(mean),
            'std': float(std),
            'variance': float(variance),
            'entropy': float(entropy),
            'suspicion': suspicion,
            'message': message
        }

    def generate_visualizations(self):
        """Визуализация жасау"""
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))

        # 1. Толқын формасы
        time = np.linspace(0, self.duration, len(self.audio_data))
        sample_size = min(1000, len(self.audio_data))
        axes[0].plot(time[:sample_size], self.audio_data[:sample_size], color='#4F46E5', linewidth=0.8)
        axes[0].set_title('Audio Толқын Формасы', fontsize=12, fontweight='bold', color='#1F2937')
        axes[0].set_xlabel('Уақыт (с)', fontsize=10)
        axes[0].set_ylabel('Амплитуда', fontsize=10)
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].set_facecolor('#F9FAFB')

        # 2. LSB таралуы
        lsb_data = self.audio_data & 1
        axes[1].hist(lsb_data, bins=2, color='#10B981', alpha=0.7, edgecolor='black')
        axes[1].set_title('LSB Битінің Таралуы', fontsize=12, fontweight='bold', color='#1F2937')
        axes[1].set_xlabel('Бит мәні', fontsize=10)
        axes[1].set_ylabel('Жиілік', fontsize=10)
        axes[1].set_xticks([0, 1])
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].set_facecolor('#F9FAFB')

        # 3. Спектр
        fft_data = fft(self.audio_data)
        freqs = fftfreq(len(self.audio_data), 1 / self.sample_rate)
        positive_freqs = freqs[:len(freqs) // 2]
        magnitude = np.abs(fft_data[:len(fft_data) // 2])

        plot_size = len(positive_freqs) // 10
        axes[2].semilogy(positive_freqs[:plot_size], magnitude[:plot_size], color='#EF4444', linewidth=0.8)
        axes[2].set_title('Жиілік Спектрі', fontsize=12, fontweight='bold', color='#1F2937')
        axes[2].set_xlabel('Жиілік (Hz)', fontsize=10)
        axes[2].set_ylabel('Магнитуда (log)', fontsize=10)
        axes[2].grid(True, alpha=0.3, linestyle='--')
        axes[2].set_facecolor('#F9FAFB')

        plt.tight_layout()

        # Base64-ға түрлендіру
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        plt.close()

        return img_base64


class LSBSteganography:
    @staticmethod
    def hide_message(audio_data, sample_rate, message):
        """Хабарламаны жасыру"""
        binary_message = ''.join(format(ord(c), '08b') for c in message)
        binary_message += '1111111111111110'

        if len(binary_message) > len(audio_data):
            return None, "Қате: Хабарлама тым ұзын!"

        stego_audio = audio_data.copy()
        for i, bit in enumerate(binary_message):
            stego_audio[i] = (stego_audio[i] & ~1) | int(bit)

        return stego_audio, "Сәтті жасырылды!"

    @staticmethod
    def extract_message(audio_data):
        """Хабарламаны алу"""
        binary_message = ''.join(str(sample & 1) for sample in audio_data)

        terminator = '1111111111111110'
        end_index = binary_message.find(terminator)

        if end_index == -1:
            return None

        binary_message = binary_message[:end_index]

        message = ''
        for i in range(0, len(binary_message), 8):
            byte = binary_message[i:i + 8]
            if len(byte) == 8:
                message += chr(int(byte, 2))

        return message


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'Файл жүктелмеді'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'Файл таңдалмаған'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Тек WAV форматы қолдау көрсетіледі'}), 400

    try:
        # Аудионы жүктеу
        audio_bytes = file.read()
        audio_buffer = io.BytesIO(audio_bytes)
        sample_rate, audio_data = wavfile.read(audio_buffer)

        # Stereo -> Mono
        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        # Талдау
        detector = AudioSteganographyDetector(audio_data, sample_rate)

        lsb_result = detector.lsb_analysis()
        spectral_result = detector.spectral_analysis()
        stat_result = detector.statistical_analysis()

        # Визуализация
        visualization = detector.generate_visualizations()

        # Жалпы қорытынды
        suspicion_count = sum([
            lsb_result['suspicion_level'] == 'HIGH',
            spectral_result['suspicion'],
            stat_result['suspicion']
        ])

        if suspicion_count >= 2:
            overall = {
                'level': 'HIGH',
                'message': '🔴 ЖОҒАРЫ ЫҚТИМАЛДЫҚ: Файлда стеганография бар!',
                'color': 'red'
            }
        elif suspicion_count == 1:
            overall = {
                'level': 'MEDIUM',
                'message': '🟡 ОРТАША ЫҚТИМАЛДЫҚ: Қосымша тексеру қажет',
                'color': 'yellow'
            }
        else:
            overall = {
                'level': 'LOW',
                'message': '🟢 ТӨМЕН ЫҚТИМАЛДЫҚ: Файл таза болып көрінеді',
                'color': 'green'
            }

        return jsonify({
            'success': True,
            'file_info': {
                'name': file.filename,
                'sample_rate': int(sample_rate),
                'duration': float(len(audio_data) / sample_rate),
                'samples': int(len(audio_data))
            },
            'lsb_analysis': lsb_result,
            'spectral_analysis': spectral_result,
            'statistical_analysis': stat_result,
            'overall': overall,
            'visualization': visualization
        })

    except Exception as e:
        return jsonify({'error': f'Талдау қатесі: {str(e)}'}), 500


@app.route('/hide', methods=['POST'])
def hide_message():
    if 'file' not in request.files:
        return jsonify({'error': 'Файл жүктелмеді'}), 400

    file = request.files['file']
    message = request.form.get('message', '')

    if not message:
        return jsonify({'error': 'Хабарлама енгізілмеген'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Тек WAV форматы қолдау көрсетіледі'}), 400

    try:
        # Аудионы жүктеу
        audio_bytes = file.read()
        audio_buffer = io.BytesIO(audio_bytes)
        sample_rate, audio_data = wavfile.read(audio_buffer)

        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        # Хабарламаны жасыру
        stego_audio, msg = LSBSteganography.hide_message(audio_data, sample_rate, message)

        if stego_audio is None:
            return jsonify({'error': msg}), 400

        # Файлды сақтау
        output_buffer = io.BytesIO()
        wavfile.write(output_buffer, sample_rate, stego_audio.astype(audio_data.dtype))
        output_buffer.seek(0)

        return send_file(
            output_buffer,
            mimetype='audio/wav',
            as_attachment=True,
            download_name='stego_audio.wav'
        )

    except Exception as e:
        return jsonify({'error': f'Қате: {str(e)}'}), 500


@app.route('/extract', methods=['POST'])
def extract_message():
    if 'file' not in request.files:
        return jsonify({'error': 'Файл жүктелмеді'}), 400

    file = request.files['file']

    if not allowed_file(file.filename):
        return jsonify({'error': 'Тек WAV форматы қолдау көрсетіледі'}), 400

    try:
        audio_bytes = file.read()
        audio_buffer = io.BytesIO(audio_bytes)
        sample_rate, audio_data = wavfile.read(audio_buffer)

        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        message = LSBSteganography.extract_message(audio_data)

        if message is None:
            return jsonify({
                'success': False,
                'message': 'Жасырын хабарлама табылмады'
            })

        return jsonify({
            'success': True,
            'message': message
        })

    except Exception as e:
        return jsonify({'error': f'Қате: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
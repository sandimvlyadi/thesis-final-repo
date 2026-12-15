"""User-facing text of the prediction page (Indonesian). Code and comments elsewhere stay in English."""

from __future__ import annotations

TITLE = 'Prediksi Skor'
UPLOAD = 'Unggah radiograf satu tangan'
UPLOAD_HELP = (
    'Belum ada pendeteksi sendi otomatis: gambar harus salah satu radiograf tangan RAM-H1200, dan kotak sendinya '
    'diambil dari anotasi dataset. Gunakan file BMP atau PNG asli dari dataset.'
)
NO_RUNS = 'Tidak ada run dengan weight model di folder runs.'
NO_DATA = 'Dataset RAM-H1200 tidak ditemukan. Atur RAM_H1200_ROOT di .env.'
EXAMPLES = 'Pilih dari Contoh'
EXAMPLE_CAPTION = '{patient} · {side}  \n{exact}/{n} tepat · skor {total}'
PREPARING = 'Menyiapkan contoh…'
WORKING = 'Mencocokkan gambar dengan dataset dan menjalankan model…'
ERR_DECODE = 'File ini tidak bisa dibaca sebagai gambar 8-bit.'
ERR_NOT_FOUND = (
    'Gambar ini tidak ditemukan di dataset RAM-H1200. Karena belum ada pendeteksi sendi otomatis, prediksi hanya bisa '
    'dibuat untuk radiograf tangan dari dataset dengan piksel yang sama persis. File JPG atau gambar yang sudah '
    'dipotong, diperkecil, atau diedit tidak akan cocok.'
)
ERR_NO_JOINTS = 'Tangan ini tidak punya kotak sendi beranotasi.'
FOUND = '{case} · {patient} · {date} · {side}'
SIDES = {'L': 'Kiri', 'R': 'Kanan'}
NOT_EXACT = 'Potongan {n} sendi tidak sama persis dengan ROI dataset: {joints}.'

# browser side (components/predict_view.js)
VIEW = {
    'aria_image': 'Radiograf tangan dengan kotak sendi dan grade prediksi',
    'legend': 'Grade SvdH',
    'joint': 'Sendi',
    'status_boxes': 'Membaca kotak sendi dari anotasi dataset…',
    'status_joint': 'Memprediksi sendi {joint} ({i}/{n})…',
    'status_cal': 'Menerapkan temperature scaling dan rentang conformal…',
    'skip': 'Lewati animasi',
    'total': 'Skor erosi tangan',
    'truth_toggle': 'Label Dataset',
    'range_title': 'Rentang conformal',
    'zoom': 'Klik untuk memperbesar',
    'zoom_in': 'Perbesar',
    'zoom_out': 'Perkecil',
    'rot_left': 'Putar kiri 90°',
    'rot_right': 'Putar kanan 90°',
    'flip_h': 'Balik horizontal',
    'flip_v': 'Balik vertikal',
    'invert': 'Negatif',
    'reset': 'Reset',
    'rotation': 'Rotasi',
    'brightness': 'Kecerahan',
    'contrast': 'Kontras',
    'hint': 'Klik kotak sendi untuk melihat detail prediksi.',
    'grade': 'Grade',
    'input': 'Potongan sendi {joint}',
    'close': 'Tutup',
}

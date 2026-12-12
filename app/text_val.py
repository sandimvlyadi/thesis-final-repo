"""User-facing text of the expert validation pages (Indonesian). Code and comments elsewhere stay in English."""

from __future__ import annotations

PAGE_TITLE = 'Validasi Ahli'
NOT_READY = (
    'File validasi belum lengkap di `{d}`. Jalankan `scripts/make_priority_list.py` dan '
    '`scripts/make_model_outputs.py` lebih dulu.'
)
NO_LOGIN = 'Login belum tersedia. Untuk uji coba lokal, atur `THESIS_APP_DEV_USER` di environment.'
DEV_USER_NOTE = 'Mode uji coba lokal: akun `{u}` (superadmin). Data akun ini tidak dihitung dalam analisis.'

# joints: dataset code -> name, in the order they are scored (fingers distal to proximal, then the wrist)
JOINT_NAMES = {
    'IP': 'IP ibu jari',
    'PIP-I': 'PIP jari telunjuk',
    'PIP-M': 'PIP jari tengah',
    'PIP-R': 'PIP jari manis',
    'PIP-S': 'PIP jari kelingking',
    'MCP-T': 'MCP ibu jari',
    'MCP-I': 'MCP jari telunjuk',
    'MCP-M': 'MCP jari tengah',
    'MCP-R': 'MCP jari manis',
    'MCP-S': 'MCP jari kelingking',
    'CMC-T': 'CMC ibu jari',
    'Tm': 'Trapezium',
    'S': 'Skafoid',
    'L': 'Lunatum',
    'R': 'Radius distal',
    'U': 'Ulna distal',
}

# list of hands
LIST_TITLE = 'Daftar pasien'
LIST_INTRO = (
    'Pilih satu baris untuk membuka tangan yang akan dinilai. Tangan Prioritas 1 sama untuk semua ahli dan menjadi '
    'target minimum.'
)
TARGET = 'Target Prioritas 1'
TARGET_VALUE = '{done} dari {total} tangan selesai'
FILTER = 'Tampilkan'
FILTERS = {'all': 'Semua', 'P1': 'Prioritas 1', 'P2': 'Prioritas 2', 'other': 'Lainnya'}
TIER_NAMES = {'P1': 'Prioritas 1', 'P2': 'Prioritas 2', 'other': 'Lainnya', 'practice': 'Latihan'}
COL_TIER = 'Prioritas'
COL_PATIENT = 'Pasien'
COL_VISIT = 'Kunjungan'
COL_SIDE = 'Tangan'
COL_STATUS = 'Status'
SIDES = {'L': 'Kiri', 'R': 'Kanan'}
STATUS = {None: 'Belum dibuka', 'phase1': 'Fase 1', 'phase2': 'Fase 2', 'done': 'Selesai'}

# one hand, phase 1
BACK = 'Daftar pasien'
HAND_TITLE = 'Pasien {p} · {d} · Tangan {s}'
PHASE1 = 'Fase 1 · Penilaian buta'
PHASE1_INTRO = 'Klik sendi pada radiograf, lalu beri skor erosi. Skor masih bisa diubah sampai penilaian buta dikirim.'
HAND_HINT = 'Abu-abu = belum dinilai, hijau = sudah dinilai (angka = skor Anda), merah = sendi yang sedang dibuka.'
JOINT_OF = 'Sendi {i} dari {n}'
SCORE = 'Skor erosi'
UNGRADABLE = 'Tidak dapat dinilai'
CONFIDENCE = 'Keyakinan (opsional)'
CONFIDENCE_NAMES = {'rendah': 'Rendah', 'sedang': 'Sedang', 'tinggi': 'Tinggi'}
PREV = 'Sebelumnya'
NEXT = 'Berikutnya'
PROGRESS = '{n} dari {total} sendi dinilai'
SUBMIT = 'Kirim penilaian buta'
SUBMIT_HELP = 'Aktif setelah ke-16 sendi dinilai.'
CONFIRM_TITLE = 'Kirim penilaian buta?'
CONFIRM_TEXT = (
    'Setelah dikirim, skor fase 1 untuk ke-16 sendi terkunci dan tidak bisa diubah lagi. Keluaran model baru '
    'ditampilkan sesudahnya.'
)
CONFIRM_YES = 'Ya, kirim'
CONFIRM_NO = 'Batal'

# one hand, phase 2
PHASE2 = 'Fase 2 · Tinjauan dengan model'
PHASE2_INTRO = (
    'Skor buta Anda sudah terkunci. Untuk sendi bertanda ≠ (berbeda dari grade model), pilih tetap atau revisi, '
    'lalu nilai rentang dan CAM. Sendi lain boleh ditinjau dengan cara yang sama, tetapi tidak wajib.'
)
HAND_HINT2 = (
    'Biru = model yakin (rentang satu grade), kuning = perlu dicek. Angka = skor buta Anda, ≠ = berbeda dari '
    'grade model, ✓ = jawaban lengkap, merah = sendi yang sedang dibuka.'
)
BLIND = 'Skor buta Anda'
LOCKED = 'terkunci'
NOT_GRADED = 'tidak dapat dinilai'
MODEL_GRADE = 'Grade model'
MODEL_RANGE = 'Rentang model'
FLAG_TEXT = {
    'blue': 'Biru: model yakin, rentangnya hanya satu grade.',
    'yellow': 'Kuning: perlu dicek, rentangnya lebih dari satu grade.',
}
DIFFERS = 'Skor buta Anda berbeda dari grade model.'
COL_GRADE = 'Grade'
COL_PROB = 'Probabilitas'
COL_IN_RANGE = 'Dalam rentang'
NO_GRADE4 = 'Model tidak punya grade 4 karena grade ini tidak ada di data latih.'
REQUIRED = '(wajib)'
OPTIONAL = '(opsional)'
DECISION = 'Keputusan {r}'
KEEP = 'Tetap {s}'
REVISE = 'Revisi'
REVISED = 'Skor revisi'
RANGE_OK = 'Rentang model masuk akal secara klinis? {r}'
YES_NO = {True: 'Ya', False: 'Tidak'}
CAM_RATING = 'CAM menyorot area yang relevan? {r}'
CAM_SCALE = '1 = sama sekali tidak relevan, 5 = sangat relevan.'
CAM_LABEL = 'CAM grade {g}'
CAM_NOTE = 'CAM: bagian ROI yang paling menaikkan skor model untuk grade tersebut. Nyalakan lewat kotak centang.'
PROGRESS2 = '{n} dari {total} sendi berbeda sudah lengkap'
NOTE = 'Catatan untuk tangan ini (opsional)'
FINISH = 'Tandai selesai'
FINISH_HELP = 'Aktif setelah semua sendi yang berbeda dari model sudah lengkap.'
FINISH_TITLE = 'Tandai tangan ini selesai?'
FINISH_TEXT = 'Setelah ditandai selesai, jawaban fase 2 untuk tangan ini tidak bisa diubah lagi.'
FINISH_YES = 'Ya, selesai'
DONE = 'Tangan ini sudah selesai dinilai. Terima kasih.'
COL_JOINT = 'Sendi'
COL_BLIND = 'Skor buta'
COL_MODEL = 'Grade model'
COL_RANGE = 'Rentang'
COL_DECISION = 'Keputusan'
COL_FINAL = 'Skor akhir'
DECISION_NAMES = {None: '–', 'keep': 'Tetap', 'revise': 'Revisi'}
ROI_TOOLS = 'Zoom dan kontras hanya mengubah tampilan, tidak mengubah citra.'

# SvdH erosion grades (to be checked against the scoring reference before the protocol is locked)
GRADES_TITLE = 'Definisi grade erosi SvdH'
GRADES_TEXT = """\
| Skor | Definisi |
|---|---|
| 0 | Tidak ada erosi |
| 1 | Erosi diskret (kecil) |
| 2 | Erosi lebih besar, sesuai luas permukaan sendi yang terlibat |
| 3 | Erosi lebih besar lagi, sesuai luas permukaan sendi yang terlibat |
| 4 | Erosi melewati pertengahan tulang |
| 5 | Kolaps total tulang |

Skor 2 dan 3 dibedakan menurut luas permukaan sendi yang tererosi.
"""

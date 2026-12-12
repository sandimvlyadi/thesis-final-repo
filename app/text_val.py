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
SUBMITTED = 'Penilaian buta tangan ini sudah dikirim dan terkunci.'
PHASE2_PENDING = 'Fase 2 (tinjauan dengan model) menyusul di tahap berikutnya.'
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

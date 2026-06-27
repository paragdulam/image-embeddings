import os
import fitz  # PyMuPDF


def create_snaps(pdf_path, snaps_dir, progress=None):
    os.makedirs(snaps_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    total = len(doc)

    if progress is not None:
        progress.update({'status': 'running', 'current': 0, 'total': total, 'message': 'Starting render...'})

    for page_num in range(total):
        page = doc.load_page(page_num)
        mat = fitz.Matrix(150 / 72, 150 / 72)  # 150 DPI
        pix = page.get_pixmap(matrix=mat)
        output_path = os.path.join(snaps_dir, f'page_{page_num + 1:04d}.png')
        pix.save(output_path)

        if progress is not None:
            progress.update({
                'status': 'running',
                'current': page_num + 1,
                'total': total,
                'message': f'Rendered page {page_num + 1} / {total}',
            })

    doc.close()

    if progress is not None:
        progress.update({
            'status': 'done',
            'current': total,
            'total': total,
            'message': f'Done! Created {total} snapshots.',
        })

    return total


def get_snap_files(snaps_dir):
    if not os.path.exists(snaps_dir):
        return []
    return sorted([
        os.path.join(snaps_dir, f)
        for f in os.listdir(snaps_dir)
        if f.endswith('.png')
    ])

"""Make the full BF16 native-dense GGUF from the existing canonical Strata pack."""

import argparse
from pathlib import Path

import gguf
import numpy as np

from selective_server_pack import is_native, read_index


def main(base, mixed):
    reader = gguf.GGUFReader(next(base.glob('*trunk40.gguf')))
    original = read_index(base / 'pack-trunk40')
    pack = mixed / 'pack-trunk40'
    index = read_index(pack)
    if original.keys() != index.keys():
        raise ValueError('Production and mixed indices have different tensor sets')
    names = [name for name, row in index.items() if name.startswith('blk.') and is_native(original[name]) and not is_native(row)]
    if len(names) != 250:
        raise ValueError(f'Expected 250 native BF16 projections, found {len(names)}')

    path = mixed / 'native-dense-full.gguf'
    temporary = path.with_suffix('.tmp')
    if path.exists() or temporary.exists():
        raise FileExistsError(path)
    try:
        writer = gguf.GGUFWriter(temporary, 'qwen4exp')
        writer.data_alignment = reader.alignment
        for key, field in reader.fields.items():
            if key.startswith(('GGUF.', 'split.')) or key == 'general.architecture':
                continue
            writer.add_key_value(key, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
        for name in names:
            row = index[name]
            offset, size = map(int, row[3:5])
            width, height = map(int, row[7:9])
            if row[2] != '4' or size != width * height * 2:
                raise ValueError(f'Expected packed BF16 for {name}')
            values = np.memmap(pack / 'dense.bin', mode='r', dtype=np.uint8, offset=offset, shape=(height, width * 2))
            writer.add_tensor(name, values, raw_dtype=gguf.GGMLQuantizationType.BF16)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        result = gguf.GGUFReader(temporary)
        if {tensor.name for tensor in result.tensors} != set(names):
            raise ValueError('Written GGUF tensor set does not match the canonical index')
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('production_model_dir', type=Path)
    parser.add_argument('mixed_model_dir', type=Path)
    args = parser.parse_args()
    main(args.production_model_dir, args.mixed_model_dir)

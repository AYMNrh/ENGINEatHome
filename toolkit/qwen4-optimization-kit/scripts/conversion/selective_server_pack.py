"""Keep the IQ4_XS expert trunk and use BF16 for QSA and shared-expert projections."""

from pathlib import Path
import shutil
import sys

import gguf
import numpy as np


def read_index(pack):
    with (pack / 'index.txt').open() as index:
        return {
            parts[0]: parts
            for line in index
            if (parts := line.split()) and not line.startswith('#')
        }


def is_native(row):
    return row[2:5] == ['0', '0', '0']


def main(base, mixed):
    base_pack = base / 'pack-trunk40'
    full_pack = mixed / 'pack-trunk40'
    out = mixed / 'pack-selective'
    dense_path = mixed / 'native-dense-selective.gguf'
    temporary_pack = mixed / 'pack-selective.tmp'
    temporary_dense = dense_path.with_suffix('.tmp')
    base_index, full_index = read_index(base_pack), read_index(full_pack)
    if base_index.keys() != full_index.keys():
        raise ValueError('Production and BF16 packs index different tensors')

    attention = {'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight'}
    shared = {'ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight'}
    keep_native = set()
    upgraded = []
    rows = []
    src_path = next(base.glob('*trunk40.gguf'))
    reader = gguf.GGUFReader(src_path)
    if out.exists() or dense_path.exists() or temporary_pack.exists() or temporary_dense.exists():
        raise FileExistsError('Selective pack already exists')
    temporary_pack.mkdir()
    try:
        dst_offset = 0
        src_offset = 0
        with (base_pack/'dense.bin').open('rb') as original, (full_pack/'dense.bin').open('rb') as full, (temporary_pack/'dense.bin').open('wb') as output:
            for name, old in base_index.items():
                new = full_index[name]
                upgrade = is_native(old) and not is_native(new) and name.split('.', 2)[-1] in attention | shared
                # The full pack also holds upgraded tensors whose canonical size and layout stayed the same.
                choose_full = not is_native(old) or upgrade
                row = (new if choose_full else old).copy()
                if old[7:9] != new[7:9]:
                    raise ValueError(f'Shape changed for {name}')
                if upgrade:
                    upgraded.append(name)
                original_offset, raw_size, _, device_size = map(int, row[3:7])
                if is_native(row):
                    if name.startswith('blk.'):
                        keep_native.add(name)
                else:
                    source = full if choose_full else original
                    source.seek(original_offset)
                    data = source.read(raw_size)
                    if len(data) != raw_size:
                        raise ValueError(f'Truncated tensor {name}')
                    row[3] = str(src_offset)
                    output.write(data)
                    pad = (-raw_size) % 64
                    output.write(b'\0' * pad)
                    src_offset += raw_size + pad
                row[5] = str(dst_offset)
                dst_offset += (device_size + 63) // 64 * 64
                rows.append(' '.join(row))
        if len(upgraded) != 160 or len(keep_native) != 90:
            raise ValueError(f'Unexpected placement: {len(upgraded)} upgraded, {len(keep_native)} native')
        header = f'# strata pack index v3 -- selective BF16 QSA and shared-expert projections\n# align 64 pool {dst_offset} tensors {len(rows)}\n'
        (temporary_pack/'index.txt').write_text(header + '\n'.join(rows) + '\n')
        (temporary_pack/'native_experts.txt').hardlink_to(base_pack/'native_experts.txt')
        (temporary_pack/'tokenizer').symlink_to(base_pack/'tokenizer', target_is_directory=True)

        writer = gguf.GGUFWriter(temporary_dense, 'qwen4exp')
        writer.data_alignment = reader.alignment
        for key, field in reader.fields.items():
            if key.startswith(('GGUF.', 'split.')) or key == 'general.architecture':
                continue
            writer.add_key_value(key, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
        for tensor in reader.tensors:
            if tensor.name in keep_native:
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        for name in upgraded:
            row = full_index[name]
            offset, size = map(int, row[3:5])
            width, height = map(int, row[7:9])
            if row[2] != '4' or size != width * height * 2:
                raise ValueError(f'Expected packed BF16 for {name}')
            weights = np.memmap(full_pack/'dense.bin', mode='r', dtype=np.uint8,
                                offset=offset, shape=(height, width * 2))
            writer.add_tensor(name, weights, raw_dtype=gguf.GGMLQuantizationType.BF16)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        staged = gguf.GGUFReader(temporary_dense)
        if {tensor.name for tensor in staged.tensors} != keep_native | set(upgraded):
            raise ValueError('Native dense shard does not match the selective index')
        print(f'{len(upgraded)} upgraded projections, {len(keep_native)} original native projections, '
              f'{src_offset / 2**30:.2f} GiB pack, {temporary_dense.stat().st_size / 2**30:.2f} GiB native dense')
        temporary_dense.rename(dense_path)
        temporary_pack.rename(out)
    finally:
        temporary_dense.unlink(missing_ok=True)
        if temporary_pack.exists():
            shutil.rmtree(temporary_pack)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""Bounded public source/config inventory before obtaining singing weights."""
import io
import json
from pathlib import Path,PurePosixPath
import stat
import zipfile
import requests
from prepare_muljam import HERE,atomic_json,sha256


MODEL='03b84b6fddbd265d4f413db5441460df1cf775b5'
CODE='9549c6a86d16019c817eefe4bb8183405da524cc'


def main():
    output=HERE/'results/sofa-inventory-v1'; output.mkdir(parents=True,exist_ok=False)
    downloaded=0; receipts=[]
    def fetch(url,name,cap):
        nonlocal downloaded
        response=requests.get(url,timeout=30,stream=True); response.raise_for_status()
        data=bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data)>cap: raise ValueError('Bounded metadata/source download exceeded cap')
        target=output/name; target.write_bytes(data); downloaded+=len(data)
        receipts.append({'url':url,'file':name,'bytes':len(data),'sha256':sha256(target)})
        return bytes(data)
    metadata=json.loads(fetch(f'https://huggingface.co/api/models/Silasimo/SOFA-combined/revision/{MODEL}?blobs=true','model-metadata.json',1024**2))
    if metadata['sha']!=MODEL: raise ValueError('Pinned model revision changed')
    for name in ('README.md','global_config.yaml','vocab.yaml'):
        fetch(f'https://huggingface.co/Silasimo/SOFA-combined/resolve/{MODEL}/{name}',name,1024**2)
    raw=fetch(f'https://codeload.github.com/qiuqiao/SOFA/zip/{CODE}','source.zip',8*1024**2)
    source=output/'source'; source.mkdir()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(info.file_size for info in archive.infolist())>40*1024**2: raise ValueError('Source expansion cap')
        for info in archive.infolist():
            path=PurePosixPath(info.filename)
            if (path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0]!=f'SOFA-{CODE}'
                    or any(':' in part or '\\' in part for part in path.parts) or stat.S_ISLNK(info.external_attr>>16)):
                raise ValueError('Unexpected source archive path/type')
            target=source.joinpath(*path.parts[1:])
            if not target.resolve().is_relative_to(source.resolve()): raise ValueError('Source path escaped output')
            if info.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(archive.read(info))
    receipt={'status':'source and metadata only; no weights or code executed','model_revision':MODEL,'code_revision':CODE,
             'downloaded_bytes':downloaded,'downloads':receipts,'model_files':metadata['siblings'],
             'source_files_sha256':{str(path.relative_to(source)):sha256(path) for path in source.rglob('*') if path.is_file()},
             'singalign_source_gap':'Linked public GitHub and unauthenticated official API both returned404; not a model performance result',
             'license':'SOFA code MIT; combined English SynthGT/GTSinger checkpoint CC-BY-NC-SA-4.0, local research only'}
    atomic_json(output/'receipt.json',receipt)
    print(json.dumps({'downloaded_bytes':downloaded,'source_files':len(receipt['source_files_sha256']),'model_files':metadata['siblings']}),flush=True)


if __name__=='__main__': main()

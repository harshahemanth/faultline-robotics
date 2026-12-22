"""Keep the build machine's account details out of the source distribution."""

import tarfile
from pathlib import Path

from setuptools import setup
from setuptools.command.sdist import sdist

_TAR_FORMATS = {
    "gztar": (".tar.gz", "w:gz"),
    "bztar": (".tar.bz2", "w:bz2"),
    "xztar": (".tar.xz", "w:xz"),
    "tar": (".tar", "w"),
}


def _strip_owner(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    return member


class SourceDistribution(sdist):
    def make_archive(self, base_name, format, root_dir=None, base_dir=None, **options):
        if format not in _TAR_FORMATS:
            return super().make_archive(base_name, format, root_dir, base_dir, **options)

        # Only archive the release tree that setuptools staged from the manifest.
        if not base_dir:
            raise ValueError("Missing source distribution directory")
        suffix, mode = _TAR_FORMATS[format]
        path = Path(f"{base_name}{suffix}")
        if not self.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(path, mode) as archive:
                archive.add(
                    Path(root_dir or ".") / base_dir,
                    arcname=base_dir,
                    filter=_strip_owner,
                )
        return str(path)


setup(cmdclass={"sdist": SourceDistribution})

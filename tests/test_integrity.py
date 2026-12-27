import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import data


class SplitIntegrity(unittest.TestCase):
    def test_equal_size_substitution(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'train.txt'
            path.write_text('abc' + data.END + '\n')
            raw = path.read_bytes()
            reference = {'train': dict(bytes=len(raw), documents=1,
                                       sha256=hashlib.sha256(raw).hexdigest())}
            with patch.object(data,'PRIVATE',folder), patch.object(data,'OUT',folder), \
                    patch.object(data,'EXPECTED',reference):
                data.verify()
                manifest = folder / 'assignment1.json'
                before = manifest.read_bytes()
                path.write_text('xyz' + data.END + '\n')
                with self.assertRaisesRegex(ValueError,'SHA-256'):
                    data.verify()
                self.assertEqual(before,manifest.read_bytes())

    def test_no_partial_fallback(self):
        with TemporaryDirectory() as tmp, patch.object(data,'PRIVATE',Path(tmp)):
            Path(tmp,'train.part').write_text('sample' + data.END + '\n')
            with self.assertRaises(FileNotFoundError):
                list(data.urdu('train'))

"""ZIP-wrapped image responses keep the one-picture-per-job contract."""

import io
import logging
import unittest
import zipfile
from unittest.mock import patch

from kira_plugin_nai_studio.core import client as client_module
from kira_plugin_nai_studio.core.client import image_size, unwrap_images, verify_image
from PIL import Image as PILImage


def picture(size=(8, 8), color="#228866", image_format="PNG") -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, color).save(buffer, image_format)
    return buffer.getvalue()


PNG = picture()
OTHER = picture((16, 8), "#882266")


def zipped(*entries) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, blob in entries:
            archive.writestr(name, blob)
    return buffer.getvalue()


class UnwrapImagesTests(unittest.TestCase):
    def test_single_picture_is_extracted_unchanged(self):
        data = zipped(("image_0.png", PNG))
        self.assertEqual(unwrap_images(data), [PNG])
        self.assertEqual(verify_image(data), PNG)

    def test_multiple_pictures_keep_order_and_first_is_used(self):
        data = zipped(("image_1.png", OTHER), ("image_0.png", PNG))
        self.assertEqual(unwrap_images(data), [OTHER, PNG])
        with patch.object(client_module.logger, "log") as warning:
            self.assertEqual(verify_image(data), OTHER)
        warning.assert_called_once_with(logging.WARNING, "接口归档声明了 %d 个图文件，只核验第一张，其余未读取", 2)

    def test_first_only_diagnostic_never_opens_the_second_picture(self):
        data = zipped(("image_1.png", OTHER), ("image_0.png", PNG))
        opened = []
        original_open = zipfile.ZipFile.open
        def record(archive, name, *args, **kwargs):
            opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
            return original_open(archive, name, *args, **kwargs)
        with patch.object(zipfile.ZipFile, "open", new=record), \
                patch.object(client_module.logger, "log") as warning:
            self.assertEqual(verify_image(data), OTHER)
        self.assertEqual(opened, ["image_1.png"])
        warning.assert_called_once()

    def test_a_broken_multi_picture_diagnostic_does_not_lose_the_valid_first_image(self):
        data = zipped(("image_1.png", OTHER), ("image_0.png", PNG))
        with patch.object(client_module.logger, "log", side_effect=RuntimeError("synthetic logger failure")):
            self.assertEqual(verify_image(data), OTHER)

    def test_directories_are_skipped_and_jpeg_is_accepted(self):
        jpeg = picture((12, 12), "#335577", "JPEG")
        data = zipped(("images/", b""), ("images/image_0.jpeg", jpeg))
        self.assertEqual(unwrap_images(data), [jpeg])

    def test_magic_bytes_are_enough_without_an_image_suffix(self):
        data = zipped(("sample.bin", PNG))
        self.assertEqual(unwrap_images(data), [PNG])

    def test_archive_without_pictures_raises(self):
        data = zipped(("notes.txt", b"not a picture"))
        with self.assertRaisesRegex(ValueError, "图片压缩包里没有图片"):
            unwrap_images(data)

    def test_empty_archive_raises(self):
        data = zipped()
        self.assertTrue(data.startswith(b"PK\x05\x06"))
        with self.assertRaisesRegex(ValueError, "图片压缩包里没有图片"):
            unwrap_images(data)

    def test_non_zip_passes_through_untouched(self):
        images = unwrap_images(PNG)
        self.assertEqual(images, [PNG])
        self.assertIs(images[0], PNG)
        self.assertIs(verify_image(PNG), PNG)

    def test_corrupt_pk_blob_raises(self):
        with self.assertRaisesRegex(ValueError, "图片压缩包读不出来"):
            unwrap_images(b"PK\x03\x04broken archive")

    def test_image_size_reads_the_first_picture(self):
        data = zipped(("image_0.png", OTHER), ("image_1.png", PNG))
        self.assertEqual(image_size(data), (16, 8))


if __name__ == "__main__":
    unittest.main()

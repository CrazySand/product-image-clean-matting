import base64
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image
import httpx
from openai import OpenAI


@dataclass(frozen=True)
class ResizeImageMaxDimensionResult:
    """缩放结果：最终图像字节与原始/输出尺寸。

    Attributes:
        binary: 最终图像二进制；未缩放时为源文件原始字节，缩放后为 Pillow 重新编码结果。
        origin_size: 原始图像 ``(宽, 高)`` 像素。
        size: 输出图像 ``(宽, 高)`` 像素。
    """

    binary: bytes
    origin_size: tuple[int, int]
    size: tuple[int, int]

    def __repr__(self) -> str:
        """返回简短、可用于调试的表示（不含原始字节内容）。

        Returns:
            类名、字节长度与两组尺寸的字符串。
        """
        return (
            f"{type(self).__name__}(binary=<{len(self.binary)} bytes>, "
            f"origin_size={self.origin_size!r}, size={self.size!r})"
        )

    def __str__(self) -> str:
        """返回便于 ``print`` 阅读的多行摘要。

        Returns:
            分行展示二进制大小与宽高的字符串。
        """
        ow, oh = self.origin_size
        nw, nh = self.size
        nb = len(self.binary)
        lines = (
            f"{type(self).__name__}",
            f"  binary       {nb:,} bytes",
            f"  origin_size  {ow:,} × {oh:,} px",
            f"  size         {nw:,} × {nh:,} px",
        )
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        """将当前结果中的图像二进制写入磁盘。

        Args:
            path: 目标文件路径。

        Returns:
            ``None``。

        Raises:
            OSError: 无写入权限、路径无效或其它 I/O 错误时。
        """
        Path(path).write_bytes(self.binary)


def resize_image_max_dimension(
    image_path: str | Path,
    max_side: int,
) -> ResizeImageMaxDimensionResult:
    """将图片按比例缩放，使宽度与高度都不大于 ``max_side``。

    缩放系数为 ``min(max_side / width, max_side / height)``。本函数不向磁盘写入新文件，
    结果仅通过返回值提供；需要落盘时请对返回对象调用 :meth:`ResizeImageMaxDimensionResult.save`。
    未缩放时 ``binary`` 与源文件磁盘字节一致（``read_bytes``）。

    Args:
        image_path: 输入图片路径。
        max_side: 宽、高允许的最大像素值。

    Returns:
        ``ResizeImageMaxDimensionResult``，含 ``binary``、``origin_size``、``size``。

    Raises:
        FileNotFoundError: 当 ``image_path`` 不存在时。
        ValueError: 当 ``max_side`` 小于 1 时。
    """
    if max_side < 1:
        raise ValueError("max_side 必须为正整数。")

    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"找不到文件: {src}")

    raw = src.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        origin_size = (w, h)
        scale = min(max_side / w, max_side / h)

        if scale >= 1:
            return ResizeImageMaxDimensionResult(
                binary=raw,
                origin_size=origin_size,
                size=origin_size,
            )

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        final = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        size = (new_w, new_h)

        fmt = final.format
        if not fmt:
            ext = src.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                fmt = "JPEG"
            elif ext == ".png":
                fmt = "PNG"
            elif ext == ".webp":
                fmt = "WEBP"
            else:
                fmt = "PNG"

        to_save = final
        save_kw = {}
        if fmt == "JPEG":
            save_kw["quality"] = 95
            if final.mode in ("RGBA", "P"):
                to_save = final.convert("RGB")

        buf = BytesIO()
        to_save.save(buf, format=fmt, **save_kw)
        data = buf.getvalue()

        return ResizeImageMaxDimensionResult(
            binary=data,
            origin_size=origin_size,
            size=size,
        )


def upload_image(img_bytes: bytes) -> str:
    """上传图片到图床，返回图片的 URL"""
    headers = {"X-API-Key": "NZGNJNZMSDZJD"}
    url = "http://106.53.213.65:8002/api/upload"
    response = httpx.post(url, files={"file": img_bytes}, headers=headers)
    return response.text


def remove_impurities_keep_subject_white_bg_shadow(
    img_url: str, size: tuple[int, int] | None = None
) -> bytes:
    """方舟「豆包」图生图：去掉杂质，保留主体、白底和投影。

    Args:
        img_url: 输入图 URL（须可被服务端访问）。
        size: 输出 ``(宽, 高)``；``None`` 时用 ``2K``。

    Returns:
        解码后的图像二进制（由接口 ``b64_json`` 解码得到）。

    Raises:
        openai.APIConnectionError: 连接失败。
        openai.APIStatusError: HTTP 或服务端错误。
    """
    client = OpenAI(
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("ARK_API_KEY"),
    )
    imagesResponse = client.images.generate(
        model="doubao-seedream-5-0-260128",
        prompt=(
            "基于输入图像做「去杂物 + 主体外白底」编辑，不是从零生成另一张照片；以贴合原图为先，补细节须有据可依，禁止炫技式改款。"
            "全局：画幅、构图、视角、透视与原图一致；箱包主体位置、朝向、所占画面比例不变，禁止缩放、平移或改取景。"
            "背带走向与弯曲与原图一致。"
            "【未遮挡区域】凡未被杂物挡住的包身像素：须最大限度拷贝原图纹理、色相、明暗与轮廓，"
            "外形、口袋位置、可见拉链走向、皮革颗粒等与像素级观感保持一致；禁止换款、禁止整包光滑化成塑料感。"
            "【遮挡补全区·分层补全】仅当小物件挡住包口、内衬、局部拉链或五金时：必须移除杂物。"
            "【高置信】若紧邻可见区域已露出拉链齿、拉头局部、缝线走向、皮纹/织物经纬或五金边缘："
            "允许沿同一透视与同一材质规律补足被挡部分，齿距、缝线间距、颗粒尺度须与可见段一致，"
            "锐度与对比可与可见段同级，避免「一块糊」；五金高光形状须延续邻侧已有高光逻辑，禁止凭空新增怪异高光。"
            "【低置信】若缺口内侧几乎无可见依据：只做色相与明暗的合理过渡，内衬仅给柔和体积感，"
            "不写具体印花或精密纹样；禁止臆造新款拉链头、另一种齿形或看不见的 Logo。"
            "通用：补全区纹理频率与邻域须连续过渡，禁止突然出现与邻域无关的新高频纹理块；"
            "禁止为凑画面而改齿距、改缝线款式或新增口袋与挂牌。"
            "【禁止的结构臆造】禁止凭空增加原图没有的口袋、Logo、挂牌、第二种背带扣或多出一套五金；"
            "禁止把开口补成黑洞、怪异滚边或与包型不符的缺口。"
            "背景：主体外全部为纯净正白（#FFFFFF），无脏灰大环境色。"
            "四边与四角须与中央同为纯白，禁止沿画框残留浅灰条带或照搬原背景的灰色边缘。"
            "保留主体自然投影与接触阴影，光向与原图相符；投影区内明暗平滑过渡到纯白，"
            "禁止阴影里夹杂台面纹理或灰斑；主体外轮廓保持清晰，勿糊进背景。"
            "移除落在纯白背景上的杂物后，以白底修补。"
        ),
        size=f"{size[0]}x{size[1]}" if size else "2K",
        response_format="b64_json",
        extra_body={
            "image": img_url,
            "watermark": False,
        },
    )
    return base64.b64decode(imagesResponse.data[0].b64_json)


def extract_subject(img_url: str, ) -> bytes:
    """抠图：调用接口去掉背景。

    Args:
        img_url: 输入图像 URL。

    Returns:
        解码后的图像二进制（由接口 ``b64_json`` 解码得到）。
    """
    url = "https://sync.koukoutu.com/v1/create"
    headers = {"X-API-Key": os.getenv("KOUKOUTU_API_KEY")}
    data = {
        "model_key": "background-removal",
        "image_url": img_url,  # 替换为实际图像 URL
        "output_format": "png",  # output_format是指输出的图片格式，可以指定webp和png，webp为1积分一次抠图，png为2积分一次抠图
        "crop": "0"   # 可选参数，默认为0， crop=1会裁切到边
    }
    resp = httpx.post(url, headers=headers, json=data, timeout=30)
    return resp.content


if __name__ == "__main__":

    input_image_path = "包包测试图/IMG_8301.JPG"

    # 确保宽或高不超过 5000px
    input_img: ResizeImageMaxDimensionResult = resize_image_max_dimension(
        input_image_path, 5000)

    # 去掉杂质，保留主体、白底和投影
    clean_img: bytes = remove_impurities_keep_subject_white_bg_shadow(
        upload_image(input_img.binary), input_img.size)

    with open("test.jpg", "wb") as f:
        f.write(clean_img)

    with open("test.jpg", "rb") as f:
        clean_img = f.read()

    # 抠图：调用接口去掉背景
    subject_img: bytes = extract_subject(upload_image(clean_img))

    with open("test.png", "wb") as f:
        f.write(subject_img)

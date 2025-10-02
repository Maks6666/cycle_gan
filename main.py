from style import Style
from menu import Menu
from video import VideoStyle
import torch


if __name__ == '__main__':
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    reals_original = "/Users/maxkucher/cycle_gan/reals_original"
    monet_original = "/Users/maxkucher/cycle_gan/monet_original"
    videos_original = "/Users/maxkucher/cycle_gan/videos"

    menu = Menu(reals_original, monet_original, videos_original)
    operation, mode, path = menu()

    if operation == "img":
        reals_generated = "reals_generated"
        monet_generated = "monet_generated"

        style = Style(path, device, mode, reals_generated, monet_generated)
        style()

    elif operation == "video":
        base_dir = "videos"
        dir_to_save = "videos_generated"
        video = VideoStyle(path, base_dir, dir_to_save, device)
        video()

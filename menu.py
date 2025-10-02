import os

class Menu:
    def __init__(self, reals_original, monet_original, videos_original):
        self.reals_original = reals_original
        self.monet_original = monet_original
        self.videos_original = videos_original

    def choose_operation(self):
        while True:
            try:
                print("Press to 0 handle an image or 1 to handle a video")
                operation = int(input("Choose an operation: "))
                if operation != 0 and operation != 1:
                    print("Invalid input - ")
                    continue
                break
            except ValueError:
                print("Invalid input")

        if operation == 0:
            return "img"
        if operation == 1:
            return "video"


    def choose_mode(self, operation):

        if operation == "img":
            while True:

                try:
                    print("Press 0 to realise 'real-to-monet' mode or 1 to realise 'monet-to-real' mode")
                    mode = int(input("Choose a mode: "))
                    if mode != 0 and mode != 1:
                        print("Invalid input")
                        continue

                    break

                except ValueError:
                    print("Please enter a valid mode")

            if mode == 0:
                return "real-to-monet"
            elif mode == 1:
                return "monet-to-real"

        elif operation == "video":
            return "real-to-video"

    def choose_img(self, mode):
        path = None

        if mode == "real-to-monet":
            lst = sorted(os.listdir(self.reals_original))
            for i, img in enumerate(lst):
                print(f"{i+1}: {img}")

            while True:
                try:
                    print("Choose an index of image: ")
                    idx = int(input("Index: "))
                    if idx > 0 and idx <= len(lst):
                        path = os.path.join(self.reals_original, lst[idx-1])
                        break

                    else:
                        print("Invalid input")
                        continue

                except ValueError:
                    print("Please enter a valid index")

            return path

        elif mode == "monet-to-real":
            lst = sorted(os.listdir(self.monet_original))

            for i, img in enumerate(lst):
                print(f"{i+1}: {img}")

            while True:
                try:
                    print("Choose an index of image: ")
                    idx = int(input("Index: "))
                    if idx > 0 and idx <= len(lst):
                        path = os.path.join(self.monet_original, lst[idx-1])
                        break

                    else:
                        print("Invalid input")
                        continue

                except ValueError:
                    print("Please enter a valid index")

            return path

        elif mode == "real-to-video":
            lst = sorted(os.listdir(self.videos_original))
            for i, video in enumerate(lst):
                print(f"{i+1}: {video}")

            while True:
                try:
                    print("Choose an index of video: ")
                    idx = int(input("Index: "))
                    if idx > 0 and idx <= len(lst):
                        path = os.path.join(self.videos_original, lst[idx-1])
                        break
                    else:
                        print("Invalid input")
                        continue

                except ValueError:
                    print("Please enter a valid index")

            return path

    def __call__(self):
        operation = self.choose_operation()

        mode = self.choose_mode(operation)

        path = self.choose_img(mode)
        return operation, mode, path


reals_original = "/Users/maxkucher/cycle_gan/reals_original"
monet_original = "/Users/maxkucher/cycle_gan/monet_original"
videos_original = "/Users/maxkucher/cycle_gan/videos"

# menu = Menu(reals_original, monet_original, videos_original)
# print(menu())

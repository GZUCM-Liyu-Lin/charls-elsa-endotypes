import sys
import mainfig
import graphical

if __name__ == "__main__":
    names = [k for k in sys.argv[1:] if not k.startswith("-")] or [
        "GA",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
    ]
    for n in names:
        if n == "GA":
            graphical.main()
        else:
            getattr(mainfig, "f" + n)()

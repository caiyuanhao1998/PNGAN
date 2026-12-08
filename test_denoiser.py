"""Original command-line entry point for evaluating the PNGAN denoisers."""

from inference import main


if __name__ == '__main__':
    main(default_result_dir='./results/PolyU/noise_removal/')

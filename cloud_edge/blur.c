#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { SIDE = 4096, RADIUS = 2, WINDOW = 25 };

static int clamp(int coordinate) {
    if (coordinate < 0) return 0;
    return coordinate >= SIDE ? SIDE - 1 : coordinate;
}

int main(int argc, char **argv) {
    const size_t pixels = (size_t) SIDE * SIDE;
    if (argc != 2) {
        fprintf(stderr, "Usage: blur image.raw\n");
        return 2;
    }

    uint8_t *image = malloc(pixels);
    if (!image) {
        fprintf(stderr, "Could not allocate image buffer\n");
        return 1;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        perror(argv[1]);
        free(image);
        return 1;
    }
    size_t read = fread(image, 1, pixels, file);
    int trailing = fgetc(file);
    int error = ferror(file);
    fclose(file);
    if (read != pixels || trailing != EOF || error) {
        fprintf(stderr, "Expected a 4096x4096 raw grayscale image\n");
        free(image);
        return 1;
    }

    uint64_t checksum = 0;
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            unsigned total = 0;
            for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
                const uint8_t *row = image + (size_t) clamp(y + dy) * SIDE;
                for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
                    total += row[clamp(x + dx)];
                }
            }
            checksum += total / WINDOW;
        }
    }
    printf("checksum=%llu\n", (unsigned long long) checksum);
    free(image);
    return 0;
}

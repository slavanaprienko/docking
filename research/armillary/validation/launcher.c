// Reuse the original Linux filesystem and socket policy without modifying it.
// The archived program accepts four paths and launches exactly one candidate.
#define main baseline_probe
#include "../../tributary/validation/isolated.c"
#undef main

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--probe")) return baseline_probe(argc, argv);
    if (argc != 5) return 2;
    isolate();
    char *args[] = {PYTHON, "-I", "-B", ROOT "/bin/saros", argv[1], argv[2],
                    argv[3], argv[4], NULL};
    char *env[] = {"PATH=/opt/model/bin:/usr/bin:/bin", "LANG=C.UTF-8",
                   "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                   "OPENBLAS_NUM_THREADS=1", "BLIS_NUM_THREADS=1", NULL};
    execve(PYTHON, args, env);
    perror("launch saros");
    return 126;
}

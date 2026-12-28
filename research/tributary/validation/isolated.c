// Linux validation launcher. Run from an empty per-case directory with the
// Headwaters worker, as an unprivileged user. The system and engine are read-only.
// The model can open its own case files but cannot open the roster or past outputs.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#define ROOT "/work/frozen"
#define PYTHON "/opt/model/bin/python"
#define FILE_RO LANDLOCK_ACCESS_FS_READ_FILE
#define DIR_RO (FILE_RO | LANDLOCK_ACCESS_FS_READ_DIR)
#define RUN (DIR_RO | LANDLOCK_ACCESS_FS_EXECUTE)
#define OUTPUT (DIR_RO | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_MAKE_REG)

static void check(int result, const char *operation) {
    if (result < 0) {
        perror(operation);
        exit(125);
    }
}

static void allow(int ruleset, const char *path, uint64_t permissions) {
    int fd = open(path, O_PATH | O_CLOEXEC);
    check(fd, path);
    struct landlock_path_beneath_attr rule = {
        .allowed_access = permissions,
        .parent_fd = fd
    };
    check(syscall(SYS_landlock_add_rule, ruleset, LANDLOCK_RULE_PATH_BENEATH,
                  &rule, 0), "allow path");
    close(fd);
}

static void isolate(void) {
    int abi = syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 3 || geteuid() == 0) {
        fputs("Use an unprivileged validation worker with Landlock ABI 3 or newer\n", stderr);
        exit(125);
    }
    struct landlock_ruleset_attr policy = {
        .handled_access_fs = (LANDLOCK_ACCESS_FS_TRUNCATE << 1) - 1
    };
    int fd = syscall(SYS_landlock_create_ruleset, &policy, sizeof policy, 0);
    check(fd, "create ruleset");
    allow(fd, "/usr", RUN);
    allow(fd, "/opt/model", RUN);
    allow(fd, ROOT, RUN);
    allow(fd, "/sys/devices/system/cpu", DIR_RO);
    allow(fd, "/etc/ld.so.cache", FILE_RO);
    allow(fd, "/dev/urandom", FILE_RO);
    allow(fd, "/dev/null", FILE_RO | LANDLOCK_ACCESS_FS_WRITE_FILE);
    allow(fd, ".", OUTPUT);
    check(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "no new privileges");
    check(syscall(SYS_landlock_restrict_self, fd, 0), "restrict files");
    close(fd);

    // Only standard streams are inherited. Block new sockets on the native ABI.
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_socket, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_connect, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
    };
    struct sock_fprog program = {
        .len = sizeof filter / sizeof filter[0],
        .filter = filter
    };
    check(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), "restrict network");
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--probe")) {
        // The caller must provide an ordinarily readable file outside the case.
        check(open(argv[2], O_RDONLY | O_CLOEXEC), "read probe file");
        isolate();
        if (open(argv[2], O_RDONLY) != -1 || errno != EACCES) return 1;
        if (socket(AF_INET, SOCK_STREAM, 0) != -1 || errno != EPERM) return 1;
        puts("Denied other case data and network sockets");
        return 0;
    }
    if (argc != 6 || (strcmp(argv[1], "rill") && strcmp(argv[1], "flint")
                      && strcmp(argv[1], "canopy"))) return 2;
    isolate();
    char *args[] = {PYTHON, "-I", "-B", ROOT "/bin/docking", argv[1], argv[2],
                    argv[3], argv[4], argv[5], NULL};
    char *env[] = {"PATH=/opt/model/bin:/usr/bin:/bin", "LANG=C.UTF-8",
                   "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                   "OPENBLAS_NUM_THREADS=1", "BLIS_NUM_THREADS=1", NULL};
    execve(PYTHON, args, env);
    perror("launch engine");
    return 126;
}

/*
 * vp_pool.h - the threads behind the kernels.
 *
 * A job is a function and a number of tasks. The caller and the workers take tasks from one counter, so nobody waits
 * for a worker that has not started: a short job is finished by the caller, a late worker finds nothing left, and slow
 * cores simply take fewer tasks. Kernels hold the GIL, so there is one job at a time; a kernel that is called from
 * inside a task runs its own tasks itself. The threads start with the first job that needs them.
 */
#ifndef VP_POOL_H
#define VP_POOL_H
#include <immintrin.h>

typedef void (*vp_task)(Py_ssize_t i);
#define VP_POOL_MAX 32                          /* most threads, the caller included */
#define VP_POOL_SPIN 3000                       /* pauses before an idle worker sleeps: about 40 us */
#define VP_POOL_OPEN (1LL << 32)                /* in `state`: workers may join; the low bits count those inside */

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  define VP_TLS __declspec(thread)
#  define VP_ADD(p, v) InterlockedExchangeAdd64((p), (v))
#  define VP_CAS(p, old, val) (InterlockedCompareExchange64((p), (val), (old)) == (old))
#  define VP_SET(p, v) ((void)InterlockedExchange64((p), (v)))
#  define VP_GET(p) (*(p))
#  define VP_YIELD() SwitchToThread()
#else
#  include <pthread.h>
#  include <sched.h>
#  include <unistd.h>
#  define VP_TLS __thread
#  define VP_ADD(p, v) __atomic_fetch_add((p), (v), __ATOMIC_SEQ_CST)
#  define VP_CAS(p, old, val) __sync_bool_compare_and_swap((p), (old), (val))
#  define VP_SET(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#  define VP_GET(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define VP_YIELD() sched_yield()
#endif

static struct {
    vp_task fn; Py_ssize_t n; int threads, started; char pad0[64];
    volatile long long next; char pad1[56];
    volatile long long state; char pad2[56];
    volatile long long asleep; char pad3[56];
} vp_pool;
static VP_TLS int vp_tid = 0;                   /* 0 for the caller, 1, 2, ... for the workers */
static VP_TLS int vp_in_worker = 0;             /* set while this thread runs a task */

#ifdef _WIN32
static HANDLE vp_pool_sem;
static void vp_pool_sleep(void) { WaitForSingleObject(vp_pool_sem, INFINITE); }
static void vp_pool_wake(int n) { ReleaseSemaphore(vp_pool_sem, n, NULL); }
#else
static pthread_mutex_t vp_pool_mx = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t vp_pool_cv = PTHREAD_COND_INITIALIZER; static int vp_pool_permits;
static void vp_pool_sleep(void) { pthread_mutex_lock(&vp_pool_mx); while (!vp_pool_permits) pthread_cond_wait(&vp_pool_cv, &vp_pool_mx); vp_pool_permits--; pthread_mutex_unlock(&vp_pool_mx); }
static void vp_pool_wake(int n) { pthread_mutex_lock(&vp_pool_mx); vp_pool_permits += n; pthread_mutex_unlock(&vp_pool_mx); pthread_cond_broadcast(&vp_pool_cv); }
#endif

static void vp_pool_tasks(void) {
    const vp_task fn = vp_pool.fn; const Py_ssize_t n = vp_pool.n; long long i;
    while ((i = VP_ADD(&vp_pool.next, 1)) < n) fn((Py_ssize_t)i);
}
static void vp_pool_worker(int tid) {
    int spin = 0;
    vp_tid = tid; vp_in_worker = 1;
    for (;;) {
        long long s = VP_GET(&vp_pool.state);
        if ((s & VP_POOL_OPEN) && VP_GET(&vp_pool.next) < vp_pool.n) {         /* fn and n stay as they are while anybody is inside */
            if (VP_CAS(&vp_pool.state, s, s + 1)) { vp_pool_tasks(); VP_ADD(&vp_pool.state, -1); spin = 0; }
            continue;
        }
        if (++spin < VP_POOL_SPIN) { _mm_pause(); continue; }
        VP_ADD(&vp_pool.asleep, 1);                                             /* announced before the last look, so no job is missed */
        if (!(VP_GET(&vp_pool.state) & VP_POOL_OPEN)) vp_pool_sleep();
        VP_ADD(&vp_pool.asleep, -1); spin = 0;
    }
}

#ifdef _WIN32
static DWORD WINAPI vp_pool_main(LPVOID tid) {
    THREAD_POWER_THROTTLING_STATE q; memset(&q, 0, sizeof q);                   /* full speed even when the window is in the background */
    q.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION; q.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &q, sizeof q);
    vp_pool_worker((int)(intptr_t)tid); return 0;
}
static int vp_pool_cores(void) {                                                /* physical cores */
    DWORD len = 0, p = 0; int n = 0; char *b;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len && (b = (char*)malloc(len)) != NULL) {
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b, &len))
            for (; p < len; p += ((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(b + p))->Size) n++;
        free(b);
    }
    if (!n) { SYSTEM_INFO si; GetSystemInfo(&si); n = (int)si.dwNumberOfProcessors; }
    return n;
}
static int vp_pool_spawn(int tid) { HANDLE h = CreateThread(NULL, 0, vp_pool_main, (LPVOID)(intptr_t)tid, 0, NULL); if (h) CloseHandle(h); return h != NULL; }
#else
static void *vp_pool_main(void *tid) { vp_pool_worker((int)(intptr_t)tid); return NULL; }
static int vp_pool_cores(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 3 ? (int)n / 2 : n > 0 ? (int)n : 1; }
static int vp_pool_spawn(int tid) { pthread_t t; if (pthread_create(&t, NULL, vp_pool_main, (void*)(intptr_t)tid)) return 0; pthread_detach(t); return 1; }
static void vp_pool_forked(void) {                                              /* the child of a fork has no workers yet */
    vp_pool.started = 0; vp_pool.state = 0; vp_pool.asleep = 0; vp_pool_permits = 0;
    pthread_mutex_init(&vp_pool_mx, NULL); pthread_cond_init(&vp_pool_cv, NULL);
}
#endif

/* threads in use, the caller included; VP_NUM_THREADS overrides the number of physical cores */
static int vp_pool_size(void) {
    if (!vp_pool.threads) {
        const char *e = getenv("VP_NUM_THREADS"); int n = e ? atoi(e) : 0;
        if (n < 1) n = vp_pool_cores();
        vp_pool.threads = n > VP_POOL_MAX ? VP_POOL_MAX : n;
    }
    return vp_pool.threads;
}
/* fn(0) ... fn(n - 1), in any order, on at most `threads` threads */
static void vp_run(vp_task fn, Py_ssize_t n, int threads) {
    Py_ssize_t i; int k, spin = 0; long long s;
    if (n < 2 || threads < 2 || vp_in_worker || vp_pool_size() < 2) { for (i = 0; i < n; i++) fn(i); return; }
#ifdef _WIN32
    if (!vp_pool_sem && !(vp_pool_sem = CreateSemaphoreW(NULL, 0, 0x7fffffff, NULL))) { for (i = 0; i < n; i++) fn(i); return; }
#else
    { static int hooked; if (!hooked) { hooked = 1; pthread_atfork(NULL, NULL, vp_pool_forked); } }
#endif
    vp_pool.fn = fn; vp_pool.n = n; VP_SET(&vp_pool.next, 0); VP_SET(&vp_pool.state, VP_POOL_OPEN);
    if (threads > vp_pool.threads) threads = vp_pool.threads;
    while (vp_pool.started < vp_pool.threads - 1 && vp_pool_spawn(vp_pool.started + 1)) vp_pool.started++;
    k = (int)VP_GET(&vp_pool.asleep); if (k > threads - 1) k = threads - 1; if (k > n - 1) k = (int)n - 1;
    if (k > 0) vp_pool_wake(k);
    vp_in_worker = 1; vp_pool_tasks(); vp_in_worker = 0;
    do s = VP_GET(&vp_pool.state); while (!VP_CAS(&vp_pool.state, s, s & ~VP_POOL_OPEN));
    while (VP_GET(&vp_pool.state)) { if (++spin < 4000) _mm_pause(); else VP_YIELD(); }        /* tasks that workers have begun */
}
/* the same with the number of threads chosen from the work in the job, in units of about a quarter of a nanosecond */
static void vp_run_work(vp_task fn, Py_ssize_t n, double work) {
    double t = work / 50000.0; vp_run(fn, n, t < 2 ? 1 : t > VP_POOL_MAX ? VP_POOL_MAX : (int)t);
}
#endif /* VP_POOL_H */

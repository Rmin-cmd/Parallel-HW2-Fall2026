#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <omp.h>

#define STEPS 100
#define REL_TOL 1e-10

typedef struct {
    double avg;
    double max_temp;
    double total_change;
} Diagnostics;

typedef struct {
    double *storage_a;
    double *storage_b;
    double *current;   /* timestep 100 */
    double *previous;  /* timestep 99 */
} GridPair;

static volatile double result_sink = 0.0;

static inline double update_cell(const double *old, size_t p, size_t C)
{
    return 0.25 *
        (old[p-C] + old[p+C] + old[p-1] + old[p+1]);
}

static void initialize(double *grid, size_t R, size_t C)
{
    for (size_t p = 0; p < R * C; ++p) grid[p] = 0.0;
    for (size_t j = 1; j < C - 1; ++j) grid[j] = 100.0;
}

static inline void swap_buffers(double **old, double **new)
{
    double *tmp = *old;
    *old = *new;
    *new = tmp;
}

static GridPair generate_inputs(size_t R, size_t C)
{
    size_t count = R * C;
    double *a = (double *)malloc(count * sizeof(double));
    double *b = (double *)malloc(count * sizeof(double));
    if (!a || !b) {
        free(a); free(b);
        GridPair bad = {NULL,NULL,NULL,NULL};
        return bad;
    }
    initialize(a,R,C);
    initialize(b,R,C);
    double *old = a;
    double *new = b;
    for (size_t step = 0; step < STEPS; ++step) {
        for (size_t i = 1; i < R - 1; ++i) {
            for (size_t j = 1; j < C - 1; ++j) {
                size_t p = i * C + j;
                new[p] = update_cell(old,p,C);
            }
        }
        swap_buffers(&old,&new);
    }
    /* After 100 swaps: old=t100, new=t99. */
    GridPair g = {a,b,old,new};
    return g;
}

static void free_pair(GridPair *g)
{
    free(g->storage_a); free(g->storage_b);
    g->storage_a=g->storage_b=g->current=g->previous=NULL;
}

static double compute_average_serial(const double *current, size_t R, size_t C)
{
    double sum = 0.0;
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j)
            sum += current[i*C+j];
    double L = (double)(R-2)*(double)(C-2);
    return sum/L;
}

static double compute_max_serial(const double *current, size_t R, size_t C)
{
    double m = -INFINITY;
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j) {
            double v=current[i*C+j];
            if (v>m) m=v;
        }
    return m;
}

static double compute_total_change_serial(const double *previous, const double *current,
                                          size_t R, size_t C)
{
    double sum = 0.0;
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j) {
            size_t p=i*C+j;
            sum += fabs(current[p]-previous[p]);
        }
    return sum;
}

static double compute_average_parallel(const double *current, size_t R, size_t C, int N)
{
    double sum=0.0;
    #pragma omp parallel for schedule(static) num_threads(N) default(none) shared(current,R,C) reduction(+:sum)
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j)
            sum += current[i*C+j];
    return sum/((double)(R-2)*(double)(C-2));
}

static double compute_max_parallel(const double *current, size_t R, size_t C, int N)
{
    double m=-INFINITY;
    #pragma omp parallel for schedule(static) num_threads(N) default(none) shared(current,R,C) reduction(max:m)
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j) {
            double v=current[i*C+j];
            if (v>m) m=v;
        }
    return m;
}

static double compute_total_change_parallel(const double *previous, const double *current,
                                            size_t R, size_t C, int N)
{
    double sum=0.0;
    #pragma omp parallel for schedule(static) num_threads(N) default(none) shared(previous,current,R,C) reduction(+:sum)
    for (size_t i=1;i<R-1;++i)
        for (size_t j=1;j<C-1;++j) {
            size_t p=i*C+j;
            sum += fabs(current[p]-previous[p]);
        }
    return sum;
}

static Diagnostics diagnostics_sequential(const double *previous,const double *current,size_t R,size_t C)
{
    Diagnostics d;
    d.avg=compute_average_serial(current,R,C);
    d.max_temp=compute_max_serial(current,R,C);
    d.total_change=compute_total_change_serial(previous,current,R,C);
    return d;
}

static Diagnostics diagnostics_data_parallel(const double *previous,const double *current,size_t R,size_t C,int N)
{
    Diagnostics d;
    d.avg=compute_average_parallel(current,R,C,N);
    d.max_temp=compute_max_parallel(current,R,C,N);
    d.total_change=compute_total_change_parallel(previous,current,R,C,N);
    return d;
}

/* Optional bonus: fuse average, maximum, and total-change into
   one parallel traversal with multiple reductions.  The required
   three-pass data-parallel version above remains unchanged. */
static Diagnostics diagnostics_fused_data_parallel(
    const double *previous,
    const double *current,
    size_t R,
    size_t C,
    int N)
{
    double sum = 0.0;
    double max_value = -INFINITY;
    double change_sum = 0.0;

    #pragma omp parallel for schedule(static) num_threads(N) default(none) \
        shared(previous,current,R,C) \
        reduction(+:sum,change_sum) reduction(max:max_value)
    for (size_t i = 1; i < R - 1; ++i) {
        for (size_t j = 1; j < C - 1; ++j) {
            size_t p = i * C + j;
            double cur = current[p];

            sum += cur;
            if (cur > max_value) max_value = cur;
            change_sum += fabs(cur - previous[p]);
        }
    }

    Diagnostics d;
    d.avg = sum / ((double)(R - 2) * (double)(C - 2));
    d.max_temp = max_value;
    d.total_change = change_sum;
    return d;
}

static Diagnostics diagnostics_functional(const double *previous,const double *current,size_t R,size_t C,int N)
{
    Diagnostics d={0.0,0.0,0.0};
    #pragma omp parallel sections num_threads(N) default(none) shared(previous,current,R,C,d)
    {
        #pragma omp section
        { d.avg=compute_average_serial(current,R,C); }
        #pragma omp section
        { d.max_temp=compute_max_serial(current,R,C); }
        #pragma omp section
        { d.total_change=compute_total_change_serial(previous,current,R,C); }
    }
    return d;
}

static Diagnostics diagnostics_functional_instrumented(const double *previous,const double *current,
                                                        size_t R,size_t C,int N,
                                                        int tids[3],double times[3])
{
    Diagnostics d={0.0,0.0,0.0};
    tids[0]=tids[1]=tids[2]=-1;
    times[0]=times[1]=times[2]=0.0;
    #pragma omp parallel sections num_threads(N) default(none) shared(previous,current,R,C,d,tids,times)
    {
        #pragma omp section
        {
            double t0=omp_get_wtime(); tids[0]=omp_get_thread_num();
            d.avg=compute_average_serial(current,R,C); times[0]=omp_get_wtime()-t0;
        }
        #pragma omp section
        {
            double t0=omp_get_wtime(); tids[1]=omp_get_thread_num();
            d.max_temp=compute_max_serial(current,R,C); times[1]=omp_get_wtime()-t0;
        }
        #pragma omp section
        {
            double t0=omp_get_wtime(); tids[2]=omp_get_thread_num();
            d.total_change=compute_total_change_serial(previous,current,R,C); times[2]=omp_get_wtime()-t0;
        }
    }
    return d;
}

static int parse_size(const char *s,size_t *v)
{
    if (!s) return 0;
    char *end=NULL; errno=0;
    unsigned long long x=strtoull(s,&end,10);
    if (errno || s==end || *end!='\0' || x>SIZE_MAX) return 0;
    *v=(size_t)x; return 1;
}

static int parse_int_pos(const char *s,int *v)
{
    if (!s) return 0;
    char *end=NULL; errno=0; long x=strtol(s,&end,10);
    if (errno || s==end || *end!='\0' || x<1 || x>1000000) return 0;
    *v=(int)x; return 1;
}

static int actual_threads(int N)
{
    int actual=1;
    #pragma omp parallel num_threads(N) default(none) shared(actual)
    {
        #pragma omp single
        actual=omp_get_num_threads();
    }
    return actual;
}

static double rel_limit(double ref) { return REL_TOL*fmax(1.0,fabs(ref)); }
static int diag_finite(Diagnostics d) { return isfinite(d.avg)&&isfinite(d.max_temp)&&isfinite(d.total_change); }
static double max_diag_abs_error(Diagnostics a,Diagnostics b)
{
    return fmax(fabs(a.avg-b.avg),fmax(fabs(a.max_temp-b.max_temp),fabs(a.total_change-b.total_change)));
}
static int diag_close(Diagnostics got,Diagnostics ref)
{
    return diag_finite(got) &&
        fabs(got.avg-ref.avg)<=rel_limit(ref.avg) &&
        fabs(got.max_temp-ref.max_temp)<=rel_limit(ref.max_temp) &&
        fabs(got.total_change-ref.total_change)<=rel_limit(ref.total_change);
}

static int validate_boundaries(const double *g,size_t R,size_t C)
{
    for (size_t i=0;i<R;++i) for(size_t j=0;j<C;++j) {
        if (i==0 || i==R-1 || j==0 || j==C-1) {
            double e=(i==0 && j>0 && j<C-1)?100.0:0.0;
            if (g[i*C+j]!=e) return 0;
        }
    }
    return 1;
}

static uint64_t checksum_bits(const double *a,size_t n)
{
    uint64_t h=1469598103934665603ULL;
    for(size_t i=0;i<n;++i){ uint64_t u; memcpy(&u,&a[i],sizeof u); h^=u; h*=1099511628211ULL; }
    return h;
}

static int write_binary_pair(const char *path,const GridPair *g,size_t R,size_t C)
{
    FILE *f=fopen(path,"wb"); if(!f) return 0;
    uint64_t hdr[3]={(uint64_t)R,(uint64_t)C,(uint64_t)STEPS};
    size_t n=R*C; int ok=1;
    ok &= fwrite(hdr,sizeof(uint64_t),3,f)==3;
    ok &= fwrite(g->previous,sizeof(double),n,f)==n;
    ok &= fwrite(g->current,sizeof(double),n,f)==n;
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static GridPair read_binary_pair(const char *path,size_t *R,size_t *C)
{
    GridPair bad={NULL,NULL,NULL,NULL}; FILE *f=fopen(path,"rb"); if(!f) return bad;
    uint64_t hdr[3]; if(fread(hdr,sizeof(uint64_t),3,f)!=3 || hdr[2]!=STEPS || hdr[0]<3 || hdr[1]<3){fclose(f);return bad;}
    *R=(size_t)hdr[0]; *C=(size_t)hdr[1]; size_t n=(*R)*(*C);
    double *prev=malloc(n*sizeof(double)),*cur=malloc(n*sizeof(double));
    if(!prev||!cur){free(prev);free(cur);fclose(f);return bad;}
    if(fread(prev,sizeof(double),n,f)!=n || fread(cur,sizeof(double),n,f)!=n){free(prev);free(cur);fclose(f);return bad;}
    fclose(f); GridPair g={prev,cur,cur,prev}; return g;
}

static void usage(const char *p)
{
    fprintf(stderr,
      "Usage:\n"
      "  %s sequential ROWS COLS THREADS [--repeat R]\n"
      "  %s data-parallel ROWS COLS THREADS [--repeat R]\n"
      "  %s functional-parallel ROWS COLS THREADS [--repeat R]\n"
      "  %s fused-data-parallel ROWS COLS THREADS [--repeat R]\n"
      "  %s instrument ROWS COLS THREADS\n"
      "  %s prepare-input ROWS COLS OUTFILE\n"
      "  %s profile-file VERSION THREADS INPUTFILE [--repeat R]\n",p,p,p,p,p,p,p);
}

static Diagnostics run_version(const char *v,const double *prev,const double *cur,size_t R,size_t C,int N)
{
    if(strcmp(v,"sequential")==0)
        return diagnostics_sequential(prev,cur,R,C);

    if(strcmp(v,"data-parallel")==0)
        return diagnostics_data_parallel(prev,cur,R,C,N);

    if(strcmp(v,"fused-data-parallel")==0)
        return diagnostics_fused_data_parallel(prev,cur,R,C,N);

    return diagnostics_functional(prev,cur,R,C,N);
}

int main(int argc,char **argv)
{
    if(argc<2){usage(argv[0]);return EXIT_FAILURE;}
    const char *mode=argv[1];

    if(strcmp(mode,"prepare-input")==0){
        if(argc!=5){usage(argv[0]);return EXIT_FAILURE;}
        size_t R,C; if(!parse_size(argv[2],&R)||!parse_size(argv[3],&C)||R<3||C<3){fprintf(stderr,"ERROR: ROWS,COLS >= 3\n");return EXIT_FAILURE;}
        GridPair g=generate_inputs(R,C); if(!g.current){fprintf(stderr,"ERROR: allocation failed\n");return EXIT_FAILURE;}
        int ok=write_binary_pair(argv[4],&g,R,C); free_pair(&g);
        if(!ok){fprintf(stderr,"ERROR: cannot write input file\n");return EXIT_FAILURE;}
        printf("status=OK\nrows=%zu\ncols=%zu\nsteps=%d\nfile=%s\n",R,C,STEPS,argv[4]); return EXIT_SUCCESS;
    }

    if(strcmp(mode,"profile-file")==0){
        if(argc<5){usage(argv[0]);return EXIT_FAILURE;}
        const char *v=argv[2]; int N; if(!parse_int_pos(argv[3],&N) || (strcmp(v,"sequential")&&strcmp(v,"data-parallel")&&strcmp(v,"functional-parallel")&&strcmp(v,"fused-data-parallel"))){fprintf(stderr,"ERROR: bad profile args\n");return EXIT_FAILURE;}
        size_t repeat=1; if(argc==7 && strcmp(argv[5],"--repeat")==0){if(!parse_size(argv[6],&repeat)||repeat<1)return EXIT_FAILURE;} else if(argc!=5){usage(argv[0]);return EXIT_FAILURE;}
        size_t R,C; GridPair g=read_binary_pair(argv[4],&R,&C); if(!g.current){fprintf(stderr,"ERROR: cannot read input file\n");return EXIT_FAILURE;}
        Diagnostics ref=diagnostics_sequential(g.previous,g.current,R,C),last=ref;
        double t0=omp_get_wtime();
        for(size_t r=0;r<repeat;++r){last=run_version(v,g.previous,g.current,R,C,N); result_sink += last.avg+last.max_temp+last.total_change;}
        double elapsed=omp_get_wtime()-t0; int ok=diag_close(last,ref);
        printf("version=%s\nrows=%zu\ncols=%zu\nN_requested=%d\nrepeat=%zu\ntime_s=%.17g\nok=%d\nstatus=%s\n",v,R,C,N,repeat,elapsed/(double)repeat,ok,ok?"OK":"FAIL");
        free_pair(&g); return ok?EXIT_SUCCESS:EXIT_FAILURE;
    }

    int is_seq=strcmp(mode,"sequential")==0,
        is_data=strcmp(mode,"data-parallel")==0,
        is_func=strcmp(mode,"functional-parallel")==0,
        is_fused=strcmp(mode,"fused-data-parallel")==0,
        is_inst=strcmp(mode,"instrument")==0;
    if(!is_seq&&!is_data&&!is_func&&!is_fused&&!is_inst){usage(argv[0]);return EXIT_FAILURE;}
    if(argc<5){usage(argv[0]);return EXIT_FAILURE;}
    size_t R,C; int Nreq;
    if(!parse_size(argv[2],&R)||!parse_size(argv[3],&C)||R<3||C<3||!parse_int_pos(argv[4],&Nreq)){fprintf(stderr,"ERROR: ROWS,COLS >=3 and THREADS>=1\n");return EXIT_FAILURE;}
    size_t repeat=1;
    if(argc==7 && strcmp(argv[5],"--repeat")==0){if(!parse_size(argv[6],&repeat)||repeat<1){fprintf(stderr,"ERROR: bad repeat\n");return EXIT_FAILURE;}}
    else if(argc!=5){usage(argv[0]);return EXIT_FAILURE;}

    GridPair g=generate_inputs(R,C); if(!g.current){fprintf(stderr,"ERROR: allocation failed\n");return EXIT_FAILURE;}
    size_t count=R*C; uint64_t prev_before=checksum_bits(g.previous,count),cur_before=checksum_bits(g.current,count);
    Diagnostics ref=diagnostics_sequential(g.previous,g.current,R,C);
    int N=is_seq?1:Nreq; int Nactual=is_seq?1:actual_threads(N);

    if(is_inst){
        int tids[3]; double times[3]; Diagnostics d=diagnostics_functional_instrumented(g.previous,g.current,R,C,N,tids,times);
        int ok=diag_close(d,ref) && prev_before==checksum_bits(g.previous,count) && cur_before==checksum_bits(g.current,count) && validate_boundaries(g.previous,R,C)&&validate_boundaries(g.current,R,C);
        printf("version=functional-parallel\nrows=%zu\ncols=%zu\nN_requested=%d\nN_actual=%d\n",R,C,Nreq,Nactual);
        printf("average_thread=%d\naverage_time_s=%.17g\n",tids[0],times[0]);
        printf("maximum_thread=%d\nmaximum_time_s=%.17g\n",tids[1],times[1]);
        printf("total_change_thread=%d\ntotal_change_time_s=%.17g\n",tids[2],times[2]);
        printf("avg=%.17g\nmax_temp=%.17g\ntotal_change=%.17g\nok=%d\nstatus=%s\n",d.avg,d.max_temp,d.total_change,ok,ok?"OK":"FAIL");
        free_pair(&g); return ok?EXIT_SUCCESS:EXIT_FAILURE;
    }

    /* Warm-up is intentionally outside the timed region. */
    Diagnostics warm=run_version(mode,g.previous,g.current,R,C,N); result_sink += warm.avg+warm.max_temp+warm.total_change;
    Diagnostics last=warm; double t0=omp_get_wtime();
    for(size_t r=0;r<repeat;++r){last=run_version(mode,g.previous,g.current,R,C,N); result_sink += last.avg+last.max_temp+last.total_change;}
    double elapsed=omp_get_wtime()-t0;
    int unchanged=prev_before==checksum_bits(g.previous,count) && cur_before==checksum_bits(g.current,count);
    int boundaries=validate_boundaries(g.previous,R,C)&&validate_boundaries(g.current,R,C);
    int ok=diag_close(last,ref)&&unchanged&&boundaries;
    printf("version=%s\nrows=%zu\ncols=%zu\nsteps=%d\n",mode,R,C,STEPS);
    printf("N_requested=%s\n",is_seq?"NA":argv[4]);
    if(is_seq) printf("N_actual=NA\n"); else printf("N_actual=%d\n",Nactual);
    printf("repeat=%zu\ntime_s=%.17g\n",repeat,elapsed/(double)repeat);
    printf("avg=%.17g\nmax_temp=%.17g\ntotal_change=%.17g\n",last.avg,last.max_temp,last.total_change);
    printf("ref_avg=%.17g\nref_max_temp=%.17g\nref_total_change=%.17g\n",ref.avg,ref.max_temp,ref.total_change);
    printf("max_error=%.17g\ninputs_unchanged=%d\nboundaries_ok=%d\nok=%d\nstatus=%s\n",max_diag_abs_error(last,ref),unchanged,boundaries,ok,ok?"OK":"FAIL");
    free_pair(&g); return ok?EXIT_SUCCESS:EXIT_FAILURE;
}

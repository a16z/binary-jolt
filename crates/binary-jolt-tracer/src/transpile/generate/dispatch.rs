use std::fmt::Write;

use super::{
    literal, REGION_PARAMETERS, SEGMENT_REGION_PARAMETERS, SHARD_LINKAGE, TEXT_ALIGN_MASK,
};

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_base_dispatch(output: &mut String, ids: &[u64], shift: u32, segment: bool) {
    let params = if segment {
        SEGMENT_REGION_PARAMETERS
    } else {
        REGION_PARAMETERS
    };
    writeln!(output, "typedef int (*Region)({params});").unwrap();
    match ids {
        [first, .., last] if last - first < 2 * ids.len() as u64 => {
            let width = last - first + 1;
            writeln!(output, "static Region const regions[{width}]={{").unwrap();
            for id in ids {
                writeln!(output, "[{}]=jolt_region_{id},", id - first).unwrap();
            }
            writeln!(
                output,
                "}};\nstatic Region find_region(uint64_t id){{\n\
                 uint64_t offset=id-{};\n\
                 return offset<{width}?regions[offset]:NULL;\n}}",
                literal(*first)
            )
            .unwrap();
        }
        [] => output.push_str("static Region find_region(uint64_t id){(void)id;return NULL;}\n"),
        _ => {
            output.push_str("static const struct { uint64_t id; Region run; } regions[]={\n");
            for id in ids {
                writeln!(output, "{{{},jolt_region_{id}}},", literal(*id)).unwrap();
            }
            output.push_str(
                "};\nstatic Region find_region(uint64_t id){\n\
                 size_t lo=0,hi=sizeof(regions)/sizeof(regions[0]);\n\
                 while(lo<hi){\n\
                 size_t mid=lo+(hi-lo)/2;\n\
                 if(id==regions[mid].id)return regions[mid].run;\n\
                 if(id<regions[mid].id)hi=mid;else lo=mid+1;\n}\n\
                 return NULL;\n}\n",
            );
        }
    }
    if segment {
        writeln!(
            output,
            "{SHARD_LINKAGE}int jolt_segment_dispatch({SEGMENT_REGION_PARAMETERS}){{\n\
             Region run=find_region(ip>>{shift});\n\
             if(__builtin_expect(!run,0)){{\n\
             ro->seg->tape=ro->tape_start+tape_idx;\n\
             s->count=rem;s->pc=ip;return rem==0&&!(ip&{TEXT_ALIGN_MASK})?1:2;\n}}\n\
             #if JOLT_MUSTTAIL\n\
             JOLT_SEG_TAIL(run,s,rem,ip,ro,ram,tape_idx);\n\
             #else\n\
             return run(s,rem,ip,ro,ram,tape_idx);\n\
             #endif\n}}\n\
             static inline void segment_mark_page(uint64_t *__restrict bits,uint64_t **__restrict pages,\n\
             uint64_t *__restrict last0,uint64_t *__restrict last1,uint64_t page){{\n\
             if(__builtin_expect(page!=*last0&&page!=*last1,0)){{\n\
             *last1=*last0;*last0=page;\n\
             const uint64_t mask=UINT64_C(1)<<(page&63);\n\
             uint64_t *const slot=bits+(page>>6);\n\
             if(__builtin_expect(!(*slot&mask),0)){{\n\
             *slot|=mask;*(*pages)++=page;\n}}\n}}\n}}\n\
             int jolt_execute({REGION_PARAMETERS}){{\n\
             BaseLog *const base=(BaseLog*)(void*)out;\n\
             NodeLog *const node=&base->common;\n\
             SegmentLog *const seg=base->segment;\n\
             const Undo *const undo_start=seg->undo;\n\
             const uint64_t start_row=base->source_row;\n\
             base->source_row=start_row+budget;\n\
             BaseMemory base_mem={{base,ctx,memory}};\n\
             const SegmentRO ro={{\n\
             seg->ram_words,seg->store_min_idx,seg->store_words,seg->ram_word_bias,\n\
             seg->tape_start,seg->counts,seg->census->nonzero_delta,start_row+budget,seg,&base_mem}};\n\
             segment_refresh_bounds(base);\n\
             seg->obs_max=-1;\n\
             uint64_t rem=budget;\n\
             int status;\n\
             for(;;){{\n\
             status=jolt_segment_dispatch(s,rem,s->pc,&ro,node->ram,(size_t)(seg->tape-seg->tape_start));\n\
             rem=s->count;\n\
             if(status!=5)break;\n}}\n\
             const uint64_t count=budget-rem;\n\
             base->source_row=start_row+count;\n\
             const Undo *const undo_end=seg->undo;\n\
             if(undo_start<undo_end){{\n\
             uint64_t *__restrict bits=seg->dirty_bits;\n\
             uint64_t *__restrict pages=seg->dirty_pages;\n\
             uint64_t last0=UINT64_MAX;\n\
             uint64_t last1=UINT64_MAX;\n\
             const Undo *u=undo_start;\n\
             for(;u+4<=undo_end;u+=4){{\n\
             const uint64_t p0=u[0].word>>SCOUT_PAGE_WORD_SHIFT;\n\
             const uint64_t p1=u[1].word>>SCOUT_PAGE_WORD_SHIFT;\n\
             const uint64_t p2=u[2].word>>SCOUT_PAGE_WORD_SHIFT;\n\
             const uint64_t p3=u[3].word>>SCOUT_PAGE_WORD_SHIFT;\n\
             if(__builtin_expect(((p0^last0)|(p1^last0)|(p2^last0)|(p3^last0))==0,1))continue;\n\
             segment_mark_page(bits,&pages,&last0,&last1,p0);\n\
             segment_mark_page(bits,&pages,&last0,&last1,p1);\n\
             segment_mark_page(bits,&pages,&last0,&last1,p2);\n\
             segment_mark_page(bits,&pages,&last0,&last1,p3);\n}}\n\
             for(;u<undo_end;++u){{\n\
             segment_mark_page(bits,&pages,&last0,&last1,u->word>>SCOUT_PAGE_WORD_SHIFT);\n}}\n\
             seg->dirty_pages=pages;\n}}\n\
             if(seg->obs_max>=0){{\n\
             const uint64_t hi_addr=BASE_RAM_START+((uint64_t)seg->obs_max<<3);\n\
             if(hi_addr>node->max_address)node->max_address=hi_addr;\n}}\n\
             if(node->max_address!=0&&node->max_address>=base->lowest){{\n\
             const uint64_t hi_word=(node->max_address-base->lowest)>>3;\n\
             if(hi_word>seg->census->highest_word)seg->census->highest_word=hi_word;\n}}\n\
             s->count=count;return status;\n}}"
        )
        .unwrap();
    } else {
        writeln!(
            output,
            "int jolt_execute({REGION_PARAMETERS}){{\n\
             uint64_t count=0;\n\
             for(;;){{\n\
             Region run=find_region(s->pc>>{shift});\n\
             if(!run){{s->count=count;return count>=budget?1:2;}}\n\
             int status=run(s,count<budget?budget-count:0,out,ctx,memory);\n\
             count+=s->count;\n\
             if(status!=5){{s->count=count;return status;}}\n}}\n}}"
        )
        .unwrap();
    }
}

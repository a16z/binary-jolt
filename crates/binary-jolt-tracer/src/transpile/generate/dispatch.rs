use std::fmt::Write;

use super::{literal, REGION_PARAMETERS, TEXT_ALIGN_MASK};

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_base_dispatch(output: &mut String, ids: &[u64], shift: u32, segment: bool) {
    writeln!(output, "typedef int (*Region)({REGION_PARAMETERS});").unwrap();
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
            "int jolt_execute({REGION_PARAMETERS}){{\n\
             BaseLog *const base=(BaseLog*)(void*)out;\n\
             NodeLog *const node=&base->common;\n\
             SegmentLog *const seg=base->segment;\n\
             const Undo *const undo_start=seg->undo;\n\
             uint64_t count=0;\n\
             int status;\n\
             for(;;){{\n\
             Region run=find_region(s->pc>>{shift});\n\
             if(!run){{status=count>=budget&&!(s->pc&{TEXT_ALIGN_MASK})?1:2;break;}}\n\
             status=run(s,count<budget?budget-count:0,out,ctx,memory);\n\
             count+=s->count;\n\
             if(status!=5)break;\n}}\n\
             const Undo *const undo_end=seg->undo;\n\
             if(undo_start<undo_end){{\n\
             uint64_t *const bits=seg->dirty_bits;\n\
             uint64_t *pages=seg->dirty_pages;\n\
             uint64_t last_page=UINT64_MAX;\n\
             for(const Undo *u=undo_start;u<undo_end;++u){{\n\
             const uint64_t page=u->word>>SCOUT_PAGE_WORD_SHIFT;\n\
             if(__builtin_expect(page!=last_page,0)){{\n\
             last_page=page;\n\
             const uint64_t mask=UINT64_C(1)<<(page&63);\n\
             uint64_t *const slot=bits+(page>>6);\n\
             if(__builtin_expect(!(*slot&mask),0)){{\n\
             *slot|=mask;*pages++=page;\n}}\n}}\n}}\n\
             seg->dirty_pages=pages;\n}}\n\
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

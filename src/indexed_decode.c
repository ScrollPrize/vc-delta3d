#include "indexed_internal.h"
#include "reader.h"
uint32_t vc_indexed_header_size(const uint8_t*p,size_t n) {
    if(!p||n<VC_INDEX_PREFIX||(memcmp(p,"NGI1",4)&&memcmp(p,"NGI2",4)))return 0;
    /* Smallest index: prefix, flags, three dimensions, channels, leaf, length. */
    uint32_t size=(uint32_t)read_le(p+4,4);return size>=VC_INDEX_PREFIX+7?size:0;
}
void vc_index_free(vc_chunk_index*index) {
    if(index){free(index->leaves);memset(index,0,sizeof(*index));}
}
int vc_index_read(const uint8_t*data,size_t size,uint64_t object,vc_chunk_index*result) {
    if(!result)return 0;memset(result,0,sizeof(*result));
    uint32_t header=vc_indexed_header_size(data,size);if(!header||header>size||header>object)return 0;
    const unsigned unit=data[3]=='1'?32:1;
    vc_chunk_index index={0};index.header_bytes=header;index.encoded_bytes=object;
    vc_reader r={data,header,VC_INDEX_PREFIX,1};
    index.layout=vc_get(&r,1);if(!r.ok||index.layout>1)return 0;
    for(unsigned a=0;a<3;a++)index.shape[a]=(uint32_t)(vc_varget(&r,UINT32_MAX/unit-1)+1)*unit;
    index.channels=(uint32_t)vc_varget(&r,INT32_MAX-1)+1;
    if(!r.ok||!voxels(index.shape,&index.decoded_bytes)||index.decoded_bytes>SIZE_MAX/index.channels)return 0;
    index.decoded_bytes*=index.channels;
    node*t=NULL;size_t cap=0,nt=0,needed=1;
    while(needed){
        if(!vc_reserve(&t,&cap,nt+1,sizeof(*t)))goto fail;
        unsigned tag=vc_get(&r,1);uint64_t value=0;
        if(!r.ok||tag>8)goto fail;
        if(tag<8){
            value=vc_varget(&r,UINT32_MAX-1)+1;if(tag<3)value*=unit;
            if(!r.ok||value>UINT32_MAX)goto fail;
        }
        t[nt++]=(node){tag,(uint32_t)value,0};needed--;
        if(tag<4)needed+=2;else if(tag<8)needed++;
        if(needed>r.n-r.i)goto fail;
    }
    if(!finish_tree(t,nt))goto fail;
    /* Every leaf length takes at least one byte, which bounds expansion. */
    domain root={0};memcpy(root.shape,index.shape,sizeof(root.shape));root.channels=index.channels;
    if(!expand(t,root,r.n-r.i,&index.leaves,&index.leaf_count,unit))goto fail;
    uint64_t next=header;
    for(size_t i=0;i<index.leaf_count;i++){
        vc_indexed_leaf*l=index.leaves+i;l->offset=next;l->length=vc_varget(&r,UINT64_MAX);
        if(!r.ok||l->length<4||next>object||l->length>object-next)goto fail;next+=l->length;
    }
    if(r.i!=header||next!=object)goto fail;free(t);*result=index;return 1;
fail:free(t);vc_index_free(&index);return 0;
}
/* Decode directly when the output view matches the coded shape. Otherwise
 * reuse one padded buffer, then crop/scatter straight to the final output.
 * No second logical-size leaf or copy of the encoded payload is needed. */
static int decode_region(const uint8_t*src,size_t size,const vc_indexed_leaf*l,uint8_t*out,
    size_t sx,size_t sy,size_t sz,uint8_t**scratch,size_t*capacity) {
    uint32_t coded[3];uint64_t n;
    if(!src||!out||!l||size<4||size!=l->length||l->codec!=VC_LEAF_CHOICE||
       !coded_shape(l->shape,coded)||!voxels(coded,&n)||n>SIZE_MAX)return 0;
    if(!memcmp(l->shape,coded,sizeof(coded))&&sx==1&&sy==coded[2]&&sz==(size_t)coded[1]*coded[2])
        return vc_ng_leaf_decode(src,size,coded,out,(size_t)n)==0;
    if(!vc_reserve(scratch,capacity,(size_t)n,1)||vc_ng_leaf_decode(src,size,coded,*scratch,(size_t)n))return 0;
    for(uint32_t z=0;z<l->shape[0];z++)for(uint32_t y=0;y<l->shape[1];y++){
        const uint8_t*row=*scratch+((size_t)z*coded[1]+y)*coded[2];
        uint8_t*dst=out+(size_t)z*sz+(size_t)y*sy;
        if(sx==1)memcpy(dst,row,l->shape[2]);
        else for(uint32_t x=0;x<l->shape[2];x++)dst[(size_t)x*sx]=row[x];
    }
    return 1;
}
int vc_indexed_leaf_decode(const uint8_t*src,size_t size,const vc_indexed_leaf*l,uint8_t*out,size_t count) {
    uint64_t n;if(!l||!voxels(l->shape,&n)||n!=count)return 0;
    uint8_t*scratch=NULL;size_t capacity=0;
    int ok=decode_region(src,size,l,out,1,l->shape[2],(size_t)l->shape[1]*l->shape[2],&scratch,&capacity);
    free(scratch);return ok;
}
int vc_indexed_decode(const uint8_t *src,size_t size,uint8_t *out,size_t count) {
    vc_chunk_index index;
    if(!out || !vc_index_read(src,size,size,&index)) return 0;
    if(index.decoded_bytes!=count) { vc_index_free(&index); return 0; }
    uint8_t *scratch=NULL; size_t capacity=0;
    const size_t sx=index.layout?index.channels:1,sy=(size_t)index.shape[2]*sx,sz=(size_t)index.shape[1]*sy;
    const size_t field=(size_t)(index.decoded_bytes/index.channels);
    for(size_t i=0;i<index.leaf_count;++i) {
        const vc_indexed_leaf *l=&index.leaves[i];
        size_t q=(size_t)l->origin[0]*sz+(size_t)l->origin[1]*sy+(size_t)l->origin[2]*sx;
        q+=index.layout?l->channel:(size_t)l->channel*field;
        if(!decode_region(src+l->offset,(size_t)l->length,l,out+q,sx,sy,sz,&scratch,&capacity))goto fail;
    }
    free(scratch); vc_index_free(&index); return 1;
fail:
    free(scratch); vc_index_free(&index); return 0;
}

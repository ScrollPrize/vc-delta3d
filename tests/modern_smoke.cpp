#include <vc_delta3d/codec.hpp>
#include <vc_delta3d/indexed.hpp>
#include <cassert>
#include <iostream>
extern "C" int ng_set_isa_limit(int);
int main() {
    using namespace vc_delta3d;
    std::vector<std::byte> a(32*32*32);
    for(size_t i=0;i<a.size();++i)a[i]=std::byte((i*17+i/32)%256);
    for(auto p:{Predictor::Delta,Predictor::Faster,Predictor::Fast,Predictor::Balanced,
                Predictor::Small,Predictor::Medium,Predictor::Slow,
                Predictor::Slower}){
        auto f=compress(a,{32,32,32},1,1,p);
        auto d=decompress(f,a.size());assert(d&&*d==a);
        ng_set_isa_limit(256);d=decompress(f,a.size());assert(d&&*d==a);ng_set_isa_limit(0);
        if(p>=Predictor::Fast)assert(f[0]==std::byte{'N'}||f[0]==std::byte{'H'});
        else assert(f[4]==std::byte{1});
        assert(!decompress(std::span(f).first(19),a.size()));
        assert(!decompress(f,a.size()-1));
        std::cout<<int(p)<<" "<<f.size()<<" bytes OK\n";
    }
    assert(compress(a,{32,32,32},1)[0]==std::byte{'N'});
    // Public adapters preserve the full ZYX shape without new API options.
    std::vector<std::byte> rectangle(32*64*96);
    for(size_t i=0;i<rectangle.size();i++)rectangle[i]=std::byte((i/17+i/97)%251);
    const std::array<int,3> shape={32,64,96};
    for(auto p:{Predictor::Faster,Predictor::Fast,Predictor::Balanced,
                Predictor::Small,Predictor::Medium,Predictor::Slow,Predictor::Slower}){
        auto encoded=compress(rectangle,shape,1,1,p);
        assert(encoded.size()>4&&encoded[0]==std::byte{'N'}&&encoded[1]==std::byte{'C'});
        assert(decompress(encoded,rectangle.size())==rectangle);
        IndexedOptions options;options.preset=p;options.partition={{SplitAxis::Leaf,0}};
        auto indexed=compressIndexed(rectangle,shape,1,ChannelLayout::First,options);
        auto index=readIndex(indexed,indexed.size());
        assert(index.leaves.size()==1);
        std::vector<std::byte> out(rectangle.size());
        const auto&leaf=index.leaves[0];
        assert(decodeIndexedLeaf(std::span(indexed).subspan(leaf.offset,leaf.length),leaf,out));
        assert(out==rectangle);
    }
    std::vector<std::byte> both=a;both.insert(both.end(),a.begin(),a.end());
    for(auto layout:{ChannelLayout::First,ChannelLayout::Last}){
        auto f=compressChannels(both,{32,32,32},2,layout,1);
        auto d=decompress(f,both.size());assert(d&&*d==both&&channelCount(f)==2);
        auto hn=indexedHeaderSize(f);assert(hn&&*hn>=15&&*hn<f.size());
        auto index=readIndex(std::span(f).first(*hn),f.size());assert(index.leaves.size()==2);
        assert(index.leaves[0].offset==*hn&&index.leaves[1].offset+index.leaves[1].length==f.size());
        for(const auto&leaf:index.leaves){
            std::vector<std::byte> out(a.size());
            auto payload=std::span(f).subspan(leaf.offset,leaf.length);
            ng_set_isa_limit(256);assert(decodeIndexedLeaf(payload,leaf,out));ng_set_isa_limit(0);
        }
    }
    auto f=compress(a,{16,32,64},1);assert(f[3]==std::byte{'2'});
    assert(decompress(f,a.size())==a);
    assert(compress(a,{32,32,32},1,3)==compress(a,{32,32,32},1,3,Predictor::Delta));
    assert(compress(both,{32,32,32},2)==compress(both,{32,32,32},2,1,Predictor::Delta));
    for(auto layout:{ChannelLayout::First,ChannelLayout::Last}){
        auto odd=compressChannels(both,{16,32,64},2,layout,1);
        assert(odd[3]==std::byte{'2'});
        std::vector<std::byte> dst(both.size());
        assert(decompressIndexedInto(odd,dst)&&dst==both);
        auto index=readIndex(odd,odd.size());assert(index.leaves.size()==2);
        const auto&leaf=index.leaves[0];
        std::vector<std::byte> one(a.size());
        assert(decodeIndexedLeaf(std::span(odd).subspan(leaf.offset,leaf.length),leaf,one));
    }
    auto q=compress(a,{32,32,32},1,3);quantize(a,1,3);
    assert(decompress(q,a.size())==a&&quantization(q)==3);
    std::cout<<"PASS default, all presets, legacy fallback, indexed channels, quantization, AVX2\n";
}

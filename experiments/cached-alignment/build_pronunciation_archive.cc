// One-time lossless packing of this released NUS lexicon's per-word subgraphs.
// No learned weights, arcs or pronunciations are approximated or discarded.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

struct Mapped {
  int fd; size_t size; const char *data;
  explicit Mapped(const char *path) {
    fd=open(path,O_RDONLY); if(fd<0)throw std::runtime_error("Cannot open input");
    struct stat st{}; if(fstat(fd,&st))throw std::runtime_error("Cannot stat input");
    size=st.st_size; data=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
    if(data==MAP_FAILED)throw std::runtime_error("Cannot map input");
  }
  ~Mapped(){munmap(const_cast<char*>(data),size);close(fd);}
  template<class T>T get(size_t at)const {
    if(at>size || sizeof(T)>size-at)throw std::runtime_error("Truncated input");
    T value;std::memcpy(&value,data+at,sizeof(T));return value;
  }
};
struct Arc {int32_t input,output;float weight;int32_t next;};
static_assert(sizeof(Arc)==16);
template<class T>void append(std::vector<char>&out,const T&v){
  auto p=reinterpret_cast<const char*>(&v);out.insert(out.end(),p,p+sizeof(T));
}
template<class T>void write(std::ofstream&out,const T&v){out.write(reinterpret_cast<const char*>(&v),sizeof(T));}
double now(){return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();}

int main(int argc,char**argv){try{
  if(argc!=6)throw std::runtime_error("usage: builder L.fst offsets.npy output-directory state-count deadline-epoch");
  Mapped source(argv[1]),index(argv[2]);
  const uint64_t states=std::stoull(argv[4]);const double deadline=std::stod(argv[5]);
  if(states<3 || states>200000000 || source.get<int32_t>(0)!=2125659606)
    throw std::runtime_error("Unsupported source");
  if(index.size<128+states*8 || std::memcmp(index.data,"\x93NUMPY",6))throw std::runtime_error("Invalid index");
  size_t index_start=index.size-states*8;
  if(index_start>4096)throw std::runtime_error("Unsupported index header");
  auto state_offset=[&](int32_t s){
    if(s<0 || uint64_t(s)>=states)throw std::runtime_error("Invalid destination");
    return index.get<uint64_t>(index_start+uint64_t(s)*8);
  };
  auto count=[&](int32_t s){
    auto at=state_offset(s);auto n=source.get<int64_t>(at+4);
    if(n<0 || n>20000000 || at+12+uint64_t(n)*16>source.size)throw std::runtime_error("Invalid arc span");
    return n;
  };
  auto arc=[&](int32_t s,int64_t n){return source.get<Arc>(state_offset(s)+12+uint64_t(n)*16);};
  const std::filesystem::path output(argv[3]);
  if(std::filesystem::exists(output))throw std::runtime_error("Output exists; preserved");
  std::filesystem::create_directories(output);
  std::ofstream core(output/"core.bin",std::ios::binary),words(output/"words.idx",std::ios::binary),blobs(output/"lexicon.bin",std::ios::binary);
  std::vector<uint8_t> visited((states+7)/8,0);
  uint64_t covered=3,total_words=0,total_raw=0;
  for(int32_t s=0;s<3;s++){
    visited[s/8]|=1u<<(s%8);
    float final=source.get<float>(state_offset(s));std::vector<Arc> epsilon;
    for(int64_t i=0;i<count(s);i++){
      auto a=arc(s,i);
      if(s==1 && a.output>0)continue;
      if(a.output || a.next<0 || a.next>=3)throw std::runtime_error("Unsupported shared core graph");
      epsilon.push_back(a);
    }
    write(core,final);write(core,uint32_t(epsilon.size()));
    core.write(reinterpret_cast<const char*>(epsilon.data()),epsilon.size()*sizeof(Arc));
  }
  int32_t previous_word=0;const int64_t roots=count(1);int64_t first=0;
  while(first<roots){
    if(now()>=deadline)throw std::runtime_error("Deadline reached; incomplete archive preserved");
    auto a=arc(1,first);int32_t word=a.output;
    if(word<=0 || word<=previous_word)throw std::runtime_error("Root words are not strictly grouped/sorted");
    int64_t last=first+1;while(last<roots && arc(1,last).output==word)++last;
    if(last-first>1000000)throw std::runtime_error("Word root limit");
    std::vector<int32_t> pending;std::unordered_map<int32_t,int32_t> local;
    auto remap=[&](int32_t s){
      if(s<0 || uint64_t(s)>=states)throw std::runtime_error("Invalid word destination");
      if(s<3)return -s-1;
      auto found=local.find(s);if(found!=local.end())return found->second;
      if(visited[s/8]&(1u<<(s%8)))throw std::runtime_error("State shared between words; packing refused");
      if(pending.size()>=1000000)throw std::runtime_error("Word state limit");
      int32_t id=pending.size();local.emplace(s,id);pending.push_back(s);
      visited[s/8]|=1u<<(s%8);++covered;return id;
    };
    std::vector<char> raw;append(raw,uint32_t(last-first));append(raw,uint32_t(0));
    for(auto i=first;i<last;i++){auto a=arc(1,i);a.next=remap(a.next);append(raw,a);}
    for(size_t i=0;i<pending.size();i++){
      auto s=pending[i];auto n=count(s);
      if(n>100000)throw std::runtime_error("Private state arc limit");
      append(raw,source.get<float>(state_offset(s)));append(raw,uint32_t(n));
      for(int64_t j=0;j<n;j++){
        auto a=arc(s,j);if(a.output)throw std::runtime_error("Non-epsilon output inside word");
        a.next=remap(a.next);append(raw,a);
      }
      if(raw.size()>128*1024*1024)throw std::runtime_error("Word output limit");
    }
    uint32_t nprivate=pending.size();std::memcpy(raw.data()+4,&nprivate,4);
    uLongf compressed_size=compressBound(raw.size());std::vector<unsigned char> compressed(compressed_size);
    if(compress2(compressed.data(),&compressed_size,reinterpret_cast<const Bytef*>(raw.data()),raw.size(),6)!=Z_OK)
      throw std::runtime_error("Compression failed");
    uint64_t offset=uint64_t(blobs.tellp());uint32_t crc=crc32(0,reinterpret_cast<const Bytef*>(raw.data()),raw.size());
    write(words,word);write(words,offset);write(words,uint32_t(compressed_size));write(words,uint32_t(raw.size()));write(words,crc);
    blobs.write(reinterpret_cast<const char*>(compressed.data()),compressed_size);
    if(!core || !words || !blobs || uint64_t(blobs.tellp())>1536ull*1024*1024)throw std::runtime_error("Output failed or exceeded 1.5 GiB cap");
    previous_word=word;first=last;++total_words;total_raw+=raw.size();
    if(total_words%20000==0)std::cout<<"{\"words\":"<<total_words<<",\"covered_states\":"<<covered<<",\"compressed_bytes\":"<<blobs.tellp()<<"}"<<std::endl;
  }
  if(covered!=states)throw std::runtime_error("Not every source state was preserved");
  std::ofstream receipt(output/"packed.json");
  receipt<<"{\"schema\":1,\"words\":"<<total_words<<",\"source_states\":"<<states<<",\"raw_bytes\":"<<total_raw<<",\"compressed_bytes\":"<<blobs.tellp()<<"}";
  std::cout<<"{\"complete\":true,\"words\":"<<total_words<<",\"compressed_bytes\":"<<blobs.tellp()<<"}"<<std::endl;
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}

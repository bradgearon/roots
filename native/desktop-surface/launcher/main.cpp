// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include <windows.h>
#include <objbase.h>
#include <ole2.h>
#include <oleauto.h>
#include <wtsapi32.h>
#include <UIAutomation.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cwctype>
#include <cwchar>
#include <cstring>
#include <cmath>
#include <limits>
#include <utility>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <io.h>
#include <fcntl.h>
#include "binary_pipe.h"
#ifdef ROOTS_SURFACE_OCR
#include <roapi.h>
#endif
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "../acquisition/ocr.h"
#include "../acquisition/ocr_quality.h"
#include "../compositor/retained_overlay.h"
#include "../compositor/translation_content_batch.h"
#include <sstream>
#include <unordered_set>

using Microsoft::WRL::ComPtr;
using Clock=std::chrono::steady_clock;
constexpr UINT Tick=WM_APP+1, Stop=WM_APP+2;
static DWORD ownerThread;
static std::atomic<bool> tickQueued{false};
static std::atomic<ULONGLONG> lastFastWake{0};
// At most one outstanding capture notification. Only the owner reads frames
// or performs safety checks. The periodic timer remains a quiet-source and
// final-frame watchdog, not the primary trigger for live changes.
static void requestTick() noexcept {
    if(!tickQueued.exchange(true,std::memory_order_acq_rel)){
        if(!PostThreadMessageW(ownerThread,Tick,0,0))tickQueued.store(false,std::memory_order_release);
    }
}
static void requestFastTick() noexcept {
    const auto now=GetTickCount64();
    auto prior=lastFastWake.load(std::memory_order_relaxed);
    // Bound WGC frame wakeups to roughly 30 Hz; the owner can
    // run slower if UIA or GPU readback is expensive. Never queue old frames.
    if(now-prior>=33&&lastFastWake.compare_exchange_strong(prior,now,std::memory_order_relaxed))
        requestTick();
}
static bool locked=false;
static HWND signalWindow=nullptr;
static std::wstring lower(std::wstring s) {
    for(auto& c:s) c=static_cast<wchar_t>(towlower(c)); return s;
}
namespace wire=roots::surface::pipe;
static bool binaryPipe=true;
static std::string utf8(const std::wstring& s) {
    if(s.empty())return {};
    int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),nullptr,0,nullptr,nullptr);
    if(n<=0 || n>8192) return {};
    std::string bytes(n,'\0');
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),bytes.data(),n,nullptr,nullptr))return {};
    return bytes;
}
static std::string hex(const std::wstring& s){
    const auto bytes=utf8(s);std::string out;out.reserve(bytes.size()*2);
    constexpr char digits[]="0123456789abcdef";
    for(unsigned char c:bytes){out+=digits[c>>4];out+=digits[c&15];}return out;
}
static long long utc() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
static long long mono(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
}
static bool interactive() {
    if(locked)return false;
    HDESK d=OpenInputDesktop(0,FALSE,DESKTOP_READOBJECTS);
    if(!d)return false;
    wchar_t name[64]{}; DWORD needed=0;
    bool ok=GetUserObjectInformationW(d,UOI_NAME,name,sizeof(name),&needed) && _wcsicmp(name,L"Default")==0;
    CloseDesktop(d);return ok;
}
static bool idle() {
    LASTINPUTINFO info{sizeof(info)};
    return GetLastInputInfo(&info) && DWORD(GetTickCount()-info.dwTime)>300000;
}
struct Target {
    HWND hwnd{}; DWORD pid{}; unsigned long long created{}; std::wstring process;
    bool operator==(const Target& r)const {
        return hwnd==r.hwnd && pid==r.pid && created==r.created && process==r.process;
    }
};
static Target target(const std::set<std::wstring>& excluded) {
    if(!interactive())return {};
    HWND hwnd=GetForegroundWindow(); DWORD pid=0;
    if(!hwnd || !IsWindowVisible(hwnd) || IsIconic(hwnd))return {};
    GetWindowThreadProcessId(hwnd,&pid); if(!pid || pid==GetCurrentProcessId())return {};
    DWORD session=0, own=0;
    if(!ProcessIdToSessionId(pid,&session)||!ProcessIdToSessionId(GetCurrentProcessId(),&own)||session!=own)return {};
    HANDLE p=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION,FALSE,pid);if(!p)return {};
    wchar_t buf[32768]; DWORD len=32768; FILETIME c{},e{},k{},u{};
    bool ok=QueryFullProcessImageNameW(p,0,buf,&len)&&GetProcessTimes(p,&c,&e,&k,&u);
    CloseHandle(p);if(!ok)return {};
    std::wstring name(buf,len);auto slash=name.find_last_of(L"\\/");
    name=lower(name.substr(slash==std::wstring::npos?0:slash+1));
    // No built-in process-name exclusions. Only explicit user exclusions apply.
    if(name.size()<=4||name.size()>128||!name.ends_with(L".exe")||excluded.contains(name))return {};
    DWORD affinity=0;
    // This query can fail on ordinary non-layered windows; WGC still honors OS capture protection.
    if(GetWindowDisplayAffinity(hwnd,&affinity)&&affinity!=WDA_NONE)return {};
    ULARGE_INTEGER time{};time.LowPart=c.dwLowDateTime;time.HighPart=c.dwHighDateTime;
    if(GetForegroundWindow()!=hwnd)return {};
    return {hwnd,pid,time.QuadPart,std::move(name)};
}
// Capture visible, non-editable accessibility text without reading values,
// raw keystrokes or hidden nodes. Unsafe subtrees are excluded individually;
// incomplete inspection blocks OCR, not safe text already acquired.
static std::wstring nameOf(IUIAutomationElement* element) {
    BSTR value=nullptr;
    if(FAILED(element->get_CurrentName(&value))||!value){if(value)SysFreeString(value);return {};}
    std::wstring result(value,SysStringLen(value));SysFreeString(value);return result;
}
static bool ownViewName(const std::wstring& name) {
    // Prevent our rendered knowledge from becoming fresh captured knowledge.
    // This is a presentation identity, not a process-name exclusion.
    const std::wstring title=L"Roots \u00b7 Tree";
    return name==title||name.starts_with(title+L" - ");
}
static bool usableText(const std::wstring& value) {
    return !value.empty()&&value.size()<=2000&&value.find(L'\0')==std::wstring::npos&&
        std::any_of(value.begin(),value.end(),[](wchar_t ch){return !iswspace(ch);});
}
static std::wstring textKey(const std::wstring& value) {
    std::wstring out;bool space=false;
    for(auto ch:value){
        if(iswspace(ch)){space=!out.empty();continue;}
        if(space){out+=L' ';space=false;}
        out+=static_cast<wchar_t>(towlower(ch));
    }
    return out;
}
static bool ownDiagnosticText(const std::wstring& value){
    auto s=textKey(value);
    return s.starts_with(L"surface: overlay ")||s.starts_with(L"surface translation:")||
        s.starts_with(L"surface: process ")||s.starts_with(L"surface: tesseract ")||
        s.starts_with(L"surface: windows ocr ")||s.starts_with(L"surface: ocr backend ")||s.starts_with(L"surface: tracking ")||s.starts_with(L"surface: discovery ")||s.starts_with(L"surface: detector ")||s.starts_with(L"surface: activity ")||
        s.starts_with(L"roots overlay ok")||s.starts_with(L"roots debug |")||
        s.find(L"activity intervals committed.")!=std::wstring::npos;
}
static std::wstring exactTextKey(const std::wstring& value){
    std::wstring result;bool space=false;
    for(auto c:value){
        if(iswspace(c)){space=!result.empty();continue;}
        if(space){result+=L' ';space=false;}
        result+=c;
    }
    return result;
}
static bool sameTextAt(const SurfaceText& a,const SurfaceText& b) {
    if(a.trackingId&&b.trackingId&&a.trackingId==b.trackingId)return true;
    if(textKey(a.text)!=textKey(b.text))return false;
    RECT overlap{};
    if(!IntersectRect(&overlap,&a.bounds,&b.bounds))return false;
    auto area=[](const RECT& r){return static_cast<double>(r.right-r.left)*(r.bottom-r.top);};
    const auto smallerArea=std::min(area(a.bounds),area(b.bounds));
    return smallerArea>0&&area(overlap)>=smallerArea*0.6;
}
static void addText(std::vector<SurfaceText>& rows,std::wstring value,const RECT& bounds) {
    if(rows.size()>=256||!usableText(value))return;
    SurfaceText row{std::move(value),bounds};
    if(std::none_of(rows.begin(),rows.end(),[&](const auto& prior){return sameTextAt(prior,row);}))
        rows.push_back(std::move(row));
}
static bool editableDocument(IUIAutomationElement* element) {
    // Never read the value. A writable ValuePattern or TextEditPattern marks
    // the document as an editable subtree, not ordinary browser prose.
    ComPtr<IUnknown> raw;
    if(SUCCEEDED(element->GetCurrentPattern(UIA_ValuePatternId,&raw))&&raw){
        ComPtr<IUIAutomationValuePattern> value;
        BOOL readOnly=FALSE;
        if(FAILED(raw.As(&value))||FAILED(value->get_CurrentIsReadOnly(&readOnly))||!readOnly)return true;
    }
    raw.Reset();
    return SUCCEEDED(element->GetCurrentPattern(UIA_TextEditPatternId,&raw))&&raw;
}
// Some read-only consoles and documents expose their text as a TextPattern
// rather than child labels. Read only the provider's visible, read-only
// ranges; never DocumentRange, selections, or editable values.
static bool visibleRangeBounds(IUIAutomationTextRange* range,const RECT& window,RECT& result) {
    SAFEARRAY* rectangles=nullptr;
    if(FAILED(range->GetBoundingRectangles(&rectangles))||!rectangles)return false;
    LONG low=0,high=-1;bool ok=false;
    if(SafeArrayGetDim(rectangles)==1&&SafeArrayGetElemsize(rectangles)==sizeof(double)&&
       SUCCEEDED(SafeArrayGetLBound(rectangles,1,&low))&&SUCCEEDED(SafeArrayGetUBound(rectangles,1,&high))){
        const auto count=static_cast<long long>(high)-low+1;
        double* values=nullptr;
        if(count>0&&count<=512&&count%4==0&&SUCCEEDED(SafeArrayAccessData(rectangles,reinterpret_cast<void**>(&values)))){
            ok=true;RECT combined{};bool first=true;
            for(long long i=0;i<count;i+=4){
                const double x=values[i],y=values[i+1],w=values[i+2],h=values[i+3];
                if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(w)||!std::isfinite(h)||
                   w<=0||h<=0||x<window.left-1.0||y<window.top-1.0||
                   x+w>window.right+1.0||y+h>window.bottom+1.0){ok=false;break;}
                RECT bounds{static_cast<LONG>(std::max<double>(window.left,std::floor(x))),
                    static_cast<LONG>(std::max<double>(window.top,std::floor(y))),
                    static_cast<LONG>(std::min<double>(window.right,std::ceil(x+w))),
                    static_cast<LONG>(std::min<double>(window.bottom,std::ceil(y+h)))};
                if(IsRectEmpty(&bounds)){ok=false;break;}
                if(first){combined=bounds;first=false;}else UnionRect(&combined,&combined,&bounds);
            }
            SafeArrayUnaccessData(rectangles);
            if(ok&&!first)result=combined;else ok=false;
        }
    }
    SafeArrayDestroy(rectangles);
    return ok;
}
static void readVisibleRanges(IUIAutomationElement* element,const RECT& window,
        std::vector<SurfaceText>& rows,Clock::time_point deadline) {
    if(Clock::now()>=deadline)return;
    ComPtr<IUnknown> raw;
    if(FAILED(element->GetCurrentPattern(UIA_TextPatternId,&raw))||!raw)return;
    ComPtr<IUIAutomationTextPattern> pattern;
    if(FAILED(raw.As(&pattern)))return;
    ComPtr<IUIAutomationTextRangeArray> ranges;
    int length=0;
    if(FAILED(pattern->GetVisibleRanges(&ranges))||!ranges||FAILED(ranges->get_Length(&length)))return;
    for(int i=0;i<std::min(length,32)&&Clock::now()<deadline&&rows.size()<256;++i){
        ComPtr<IUIAutomationTextRange> range;
        if(FAILED(ranges->GetElement(i,&range))||!range)continue;
        VARIANT attr;VariantInit(&attr);
        const bool readOnly=SUCCEEDED(range->GetAttributeValue(UIA_IsReadOnlyAttributeId,&attr))&&
            attr.vt==VT_BOOL&&attr.boolVal==VARIANT_TRUE;
        VariantClear(&attr);
        if(!readOnly)continue;
        RECT bounds{};
        if(!visibleRangeBounds(range.Get(),window,bounds))continue;
        BSTR value=nullptr;
        if(SUCCEEDED(range->GetText(2000,&value))&&value)addText(rows,std::wstring(value,SysStringLen(value)),bounds);
        if(value)SysFreeString(value);
    }
}
static bool labelKind(CONTROLTYPEID kind) {
    return kind==UIA_TextControlTypeId||kind==UIA_HyperlinkControlTypeId||
        kind==UIA_ButtonControlTypeId||kind==UIA_MenuItemControlTypeId||
        kind==UIA_TabItemControlTypeId||kind==UIA_CheckBoxControlTypeId||
        kind==UIA_RadioButtonControlTypeId||kind==UIA_HeaderItemControlTypeId;
}
struct UiaScan {
    std::vector<SurfaceText> rows;
    std::vector<RECT> masks;
    bool complete=false,maskReady=false,ownView=false;
    RECT inspectedBounds{};
    double largestMaskPercent=0;
    CONTROLTYPEID largestMaskType=0;
    bool largestMaskPassword=false;
};
// Build small cached queries rather than walking Chrome's entire tree with
// several cross-process COM calls per element. Never ask for edit values.
static ComPtr<IUIAutomationCondition> property(IUIAutomation* u,PROPERTYID id,long number,bool boolean=false) {
    VARIANT v{};v.vt=boolean?VT_BOOL:VT_I4;
    if(boolean)v.boolVal=number?VARIANT_TRUE:VARIANT_FALSE;else v.lVal=number;
    ComPtr<IUIAutomationCondition> c;
    if(FAILED(u->CreatePropertyCondition(id,v,&c)))c.Reset();
    return c;
}
static ComPtr<IUIAutomationCondition> combine(IUIAutomation* u,IUIAutomationCondition* a,IUIAutomationCondition* b,bool useAnd) {
    ComPtr<IUIAutomationCondition> c;
    if(!a||!b)return c;
    HRESULT hr=useAnd?u->CreateAndCondition(a,b,&c):u->CreateOrCondition(a,b,&c);
    if(FAILED(hr))c.Reset();return c;
}
static ComPtr<IUIAutomationElementArray> cached(IUIAutomation* u,IUIAutomationElement* root,
        IUIAutomationCondition* condition,bool names,bool& ok) {
    ok=false;ComPtr<IUIAutomationCacheRequest> cache;
    if(!condition||FAILED(u->CreateCacheRequest(&cache))||!cache)return {};
    ComPtr<IUIAutomationCondition> raw;
    if(FAILED(u->get_RawViewCondition(&raw))||!raw||
       FAILED(cache->put_TreeFilter(raw.Get()))||FAILED(cache->put_TreeScope(TreeScope_Element)))return {};
    for(auto id:{UIA_BoundingRectanglePropertyId,UIA_IsOffscreenPropertyId,UIA_IsPasswordPropertyId,UIA_ControlTypePropertyId})
        if(FAILED(cache->AddProperty(id)))return {};
    if(names&&FAILED(cache->AddProperty(UIA_NamePropertyId)))return {};
    ComPtr<IUIAutomationElementArray> result;
    if(FAILED(root->FindAllBuildCache(TreeScope_Subtree,condition,cache.Get(),&result)))return {};
    ok=true;return result;
}
static bool masked(const RECT& r,const std::vector<RECT>& masks) {
    return std::any_of(masks.begin(),masks.end(),[&](const RECT& m){RECT overlap{};return IntersectRect(&overlap,&r,&m)!=FALSE;});
}
// A provider may not support cached raw-view queries (some older Win32
// controls do not). Preserve useful static text through a bounded ordinary
// control walk. Unknown or editable subtrees are skipped, never inspected.
static void fallbackWalk(IUIAutomationTreeWalker* walker,IUIAutomationElement* root,const RECT& window,
        UiaScan& scan,int depth,int& visits,Clock::time_point deadline) {
    if(depth>22||visits>=768||Clock::now()>=deadline||scan.rows.size()>=256||scan.ownView)return;
    ComPtr<IUIAutomationElement> node;
    if(FAILED(walker->GetFirstChildElement(root,&node)))return;
    while(node&&visits<768&&Clock::now()<deadline&&scan.rows.size()<256&&!scan.ownView){
        ++visits;
        BOOL hidden=TRUE,password=TRUE;CONTROLTYPEID type=0;
        if(SUCCEEDED(node->get_CurrentIsOffscreen(&hidden))&&!hidden&&
           SUCCEEDED(node->get_CurrentIsPassword(&password))&&!password&&
           SUCCEEDED(node->get_CurrentControlType(&type))&&type!=UIA_EditControlTypeId&&
           !((type==UIA_DocumentControlTypeId||type==UIA_CustomControlTypeId||type==UIA_ComboBoxControlTypeId)
              &&editableDocument(node.Get()))){
            if(type==UIA_DocumentControlTypeId&&ownViewName(nameOf(node.Get()))){
                scan.ownView=true;scan.rows.clear();return;
            }
            if(labelKind(type)||type==UIA_ListItemControlTypeId||type==UIA_DataItemControlTypeId){
                RECT bounds{},clip{};
                if(SUCCEEDED(node->get_CurrentBoundingRectangle(&bounds))&&
                   IntersectRect(&clip,&bounds,&window)&&!masked(clip,scan.masks))
                    addText(scan.rows,nameOf(node.Get()),clip);
            }
            fallbackWalk(walker,node.Get(),window,scan,depth+1,visits,deadline);
        }
        ComPtr<IUIAutomationElement> next;
        if(FAILED(walker->GetNextSiblingElement(node.Get(),&next)))return;
        node=std::move(next);
    }
}
static void fallbackUia(IUIAutomation* automation,IUIAutomationElement* root,const RECT& rect,UiaScan& scan){
    ComPtr<IUIAutomationTreeWalker> walker;
    if(SUCCEEDED(automation->get_ControlViewWalker(&walker))&&walker){
        int visits=0;
        fallbackWalk(walker.Get(),root,rect,scan,0,visits,Clock::now()+std::chrono::milliseconds(750));
    }
}
static UiaScan uia(IUIAutomation* automation,HWND hwnd) {
    UiaScan scan;
    RECT rect{};
    ComPtr<IUIAutomationElement> root;
    if(!automation||!GetWindowRect(hwnd,&rect)||
       FAILED(automation->ElementFromHandle(hwnd,&root))||!root)return scan;
    scan.inspectedBounds=rect;
    if(ownViewName(nameOf(root.Get()))){scan.ownView=true;return scan;}
    BOOL pw=TRUE;CONTROLTYPEID kind=0;
    if(FAILED(root->get_CurrentIsPassword(&pw))||FAILED(root->get_CurrentControlType(&kind)))return scan;
    if(pw||kind==UIA_EditControlTypeId||(kind==UIA_DocumentControlTypeId&&editableDocument(root.Get())))return scan;

    auto visible=property(automation,UIA_IsOffscreenPropertyId,0,true);
    auto password=property(automation,UIA_IsPasswordPropertyId,1,true);
    auto edit=property(automation,UIA_ControlTypePropertyId,UIA_EditControlTypeId);
    auto textEdit=property(automation,UIA_IsTextEditPatternAvailablePropertyId,1,true);
    auto value=property(automation,UIA_IsValuePatternAvailablePropertyId,1,true);
    auto writable=property(automation,UIA_ValueIsReadOnlyPropertyId,0,true);
    auto valueEdit=combine(automation,value.Get(),writable.Get(),true);
    auto unsafe=combine(automation,password.Get(),edit.Get(),false);
    unsafe=combine(automation,unsafe.Get(),textEdit.Get(),false);
    unsafe=combine(automation,unsafe.Get(),valueEdit.Get(),false);
    unsafe=combine(automation,visible.Get(),unsafe.Get(),true);
    bool ok=false;
    auto sensitive=cached(automation,root.Get(),unsafe.Get(),false,ok);
    int count=0;
    if(ok&&(!sensitive||SUCCEEDED(sensitive->get_Length(&count)))&&count>=0&&count<=256){
        scan.maskReady=true;
        for(int k=0;k<count;++k){
            ComPtr<IUIAutomationElement> node;RECT bounds{},clip{};
            if(FAILED(sensitive->GetElement(k,&node))||!node){scan.maskReady=false;break;}
            // Chrome may return virtual/offscreen edit controls in a cached
            // result. Confirm an empty cached rectangle with current geometry
            // instead of failing the whole window for a non-rendered control.
            BOOL offscreen=FALSE;
            if(SUCCEEDED(node->get_CachedIsOffscreen(&offscreen))&&offscreen)continue;
            if(FAILED(node->get_CachedBoundingRectangle(&bounds))||IsRectEmpty(&bounds)){
                offscreen=FALSE;
                if(SUCCEEDED(node->get_CurrentIsOffscreen(&offscreen))&&offscreen)continue;
                if(FAILED(node->get_CurrentBoundingRectangle(&bounds))||IsRectEmpty(&bounds)){
                    // Unresolved visible sensitive geometry remains a hard
                    // safety failure. The independent DOM lane can read prose.
                    scan.maskReady=false;break;
                }
            }
            if(IntersectRect(&clip,&bounds,&rect)){
                scan.masks.push_back(clip);
                const double windowArea=double(rect.right-rect.left)*(rect.bottom-rect.top);
                const double fraction=windowArea>0?
                    double(clip.right-clip.left)*(clip.bottom-clip.top)*100.0/windowArea:0;
                if(fraction>scan.largestMaskPercent){
                    scan.largestMaskPercent=fraction;
                    CONTROLTYPEID type=0;BOOL password=FALSE;
                    node->get_CachedControlType(&type);node->get_CachedIsPassword(&password);
                    scan.largestMaskType=type;scan.largestMaskPassword=password!=FALSE;
                }
            }
        }
    }
    // Do not fall back to unredacted pixels when the safety query failed.
    if(!scan.maskReady){fallbackUia(automation,root.Get(),rect,scan);return scan;}

    ComPtr<IUIAutomationCondition> labels;
    for(auto type:{UIA_TextControlTypeId,UIA_HyperlinkControlTypeId,UIA_ButtonControlTypeId,
                   UIA_MenuItemControlTypeId,UIA_TabItemControlTypeId,UIA_CheckBoxControlTypeId,
                   UIA_RadioButtonControlTypeId,UIA_HeaderItemControlTypeId,UIA_DocumentControlTypeId,
                   UIA_ListItemControlTypeId,UIA_DataItemControlTypeId}) {
        auto one=property(automation,UIA_ControlTypePropertyId,type);
        if(!one)return scan;
        labels=labels?combine(automation,labels.Get(),one.Get(),false):one;
        if(!labels)return scan;
    }
    auto noPassword=property(automation,UIA_IsPasswordPropertyId,0,true);
    labels=combine(automation,labels.Get(),visible.Get(),true);
    labels=combine(automation,labels.Get(),noPassword.Get(),true);
    auto nodes=cached(automation,root.Get(),labels.Get(),true,ok);
    count=0;
    if(!ok||(nodes&&FAILED(nodes->get_Length(&count)))||count<0){fallbackUia(automation,root.Get(),rect,scan);return scan;}
    scan.complete=count<=8192;
    for(int k=0;k<std::min(count,8192);++k){
        ComPtr<IUIAutomationElement> node;RECT bounds{},clip{};CONTROLTYPEID type=0;
        if(FAILED(nodes->GetElement(k,&node))||!node||
           FAILED(node->get_CachedControlType(&type))||
           FAILED(node->get_CachedBoundingRectangle(&bounds))){
            scan.complete=false;continue;
        }
        if(!IntersectRect(&clip,&bounds,&rect))continue;
        BSTR raw=nullptr;
        if(FAILED(node->get_CachedName(&raw))||!raw){if(raw)SysFreeString(raw);continue;}
        std::wstring name(raw,SysStringLen(raw));SysFreeString(raw);
        if(type==UIA_DocumentControlTypeId){
            if(ownViewName(name)){scan.ownView=true;scan.rows.clear();return scan;}
            continue;
        }
        if(!masked(clip,scan.masks))addText(scan.rows,std::move(name),clip);
    }
    // Visible read-only ranges are a secondary semantic path (e.g. terminals).
    if(scan.rows.empty()&&scan.complete&&scan.masks.empty())
        readVisibleRanges(root.Get(),rect,scan.rows,Clock::now()+std::chrono::milliseconds(500));
    if(scan.rows.empty()&&!scan.ownView)fallbackUia(automation,root.Get(),rect,scan);
    return scan;
}
static void CALLBACK foreground(HWINEVENTHOOK,DWORD,HWND,LONG,LONG,DWORD,DWORD) {
    requestTick();
}
static LRESULT CALLBACK signalProc(HWND hwnd,UINT message,WPARAM w,LPARAM l) {
    if(message==WM_WTSSESSION_CHANGE) {
        if(w==WTS_SESSION_LOCK || w==WTS_CONSOLE_DISCONNECT || w==WTS_REMOTE_DISCONNECT) locked=true;
        if(w==WTS_SESSION_UNLOCK || w==WTS_CONSOLE_CONNECT || w==WTS_REMOTE_CONNECT) locked=false;
        requestTick();return 0;
    }
    if(message==WM_TIMER){requestTick();return 0;}
    return DefWindowProcW(hwnd,message,w,l);
}
// Pipe schema: kind, session, pid, creation, hwnd, UTC start/end, monotonic us
// start/end, process UTF8-hex, bounds (source coordinate space), text UTF8-hex.
static void emit(const char* kind,unsigned long long session,const Target& t,long long startUtc,long long endUtc,
        Clock::time_point start,Clock::time_point end,const RECT& b,const std::wstring& content) {
    const auto text=binaryPipe?utf8(content):hex(content),process=binaryPipe?utf8(t.process):hex(t.process);
    if(process.empty()||text.empty()||std::none_of(content.begin(),content.end(),[](wchar_t ch){return !iswspace(ch);}))return;
    if(binaryPipe){
        uint8_t code=std::strcmp(kind,"uia")==0?1:std::strcmp(kind,"ocr")==0?2:std::strcmp(kind,"focused")==0?3:4;
        std::cout<<wire::observed(code,session,t.pid,t.created,reinterpret_cast<uintptr_t>(t.hwnd),
            startUtc,endUtc,mono(start),mono(end),b.left,b.top,b.right,b.bottom,process,text)<<std::flush;
        return;
    }
    std::cout<<kind<<'\t'<<session<<'\t'<<t.pid<<'\t'<<t.created<<'\t'<<reinterpret_cast<uintptr_t>(t.hwnd)
        <<'\t'<<startUtc<<'\t'<<endUtc<<'\t'<<mono(start)<<'\t'<<mono(end)<<'\t'<<process
        <<'\t'<<b.left<<','<<b.top<<','<<b.right<<','<<b.bottom<<'\t'<<text<<'\n'<<std::flush;
}
// Translation results enter the render mailbox; this is not a command or
// a window-control protocol. All placement remains owned by current capture.
static std::wstring fromUtf8(std::string_view bytes){
    if(bytes.empty()||bytes.size()>8192)return {};
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,bytes.data(),static_cast<int>(bytes.size()),nullptr,0);
    if(n<=0)return {};
    std::wstring text(n,L'\0');
    if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,bytes.data(),static_cast<int>(bytes.size()),text.data(),n))return {};
    return text;
}
static std::wstring unhex(const std::string& value){
    if(value.empty()||value.size()>16384||value.size()%2)return {};
    auto digit=[](char ch)->int{if(ch>='0'&&ch<='9')return ch-'0';if(ch>='a'&&ch<='f')return ch-'a'+10;
        if(ch>='A'&&ch<='F')return ch-'A'+10;return -1;};
    std::string bytes;bytes.reserve(value.size()/2);
    for(size_t i=0;i<value.size();i+=2){int a=digit(value[i]),b=digit(value[i+1]);if(a<0||b<0)return {};
        bytes.push_back(static_cast<char>((a<<4)|b));}
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,bytes.data(),static_cast<int>(bytes.size()),nullptr,0);
    if(n<=0)return {};
    std::wstring text(n,L'\0');
    if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,bytes.data(),static_cast<int>(bytes.size()),text.data(),n))return {};
    return text;
}
// Experience is a durable-intake permission, not an overlay lifetime.
// Only the capture thread publishes epoch boundaries on stdout.
static bool validEpoch(const std::string& value){
    return value=="-"||(value.size()==32&&std::all_of(value.begin(),value.end(),[](char ch){
        return (ch>='0'&&ch<='9')||(ch>='a'&&ch<='f');
    }));
}
struct ExperienceEpoch{
    std::mutex gate;
    std::string value;
    explicit ExperienceEpoch(std::string initial):value(std::move(initial)){}
    std::string read(){std::lock_guard lock(gate);return value;}
    void set(std::string next){std::lock_guard lock(gate);value=std::move(next);}
};
static void readControl(std::shared_ptr<RetainedOverlay> overlay,std::shared_ptr<ExperienceEpoch> experience){
    if(binaryPipe){
        try{
            uint16_t type;std::string core;
            while(wire::read(std::cin,type,core)){
                if(type==wire::epoch){experience->set(wire::epochValue(core));requestTick();}
                else if(type==wire::contentBatch&&overlay){
                    roots::surface::ContentResults results;
                    for(auto const& [source,replacement]:wire::pairs(core)){
                        auto a=fromUtf8(source),b=fromUtf8(replacement);
                        if(a.empty()||(!replacement.empty()&&b.empty()))throw std::runtime_error("Invalid native content UTF8");
                        results.emplace_back(std::move(a),std::move(b));
                    }
                    overlay->rememberMany(std::move(results));
                }else throw std::runtime_error("Unsupported native control record");
            }
        }catch(const std::exception&){std::cerr<<"Surface: invalid binary control pipe\n";}
        if(overlay)overlay->clear();
        PostThreadMessageW(ownerThread,Stop,0,0);return;
    }
    std::string line;
    while(std::getline(std::cin,line)){
        if(line.starts_with("\xef\xbb\xbf"))line.erase(0,3);
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line.starts_with("E\t")){
            auto value=line.substr(2);
            if(validEpoch(value)){experience->set(std::move(value));requestTick();}
            continue;
        }
        // A complete batch is decoded before it can touch the renderer.
        if(overlay&&line.starts_with("B\t")){
            if(auto results=roots::surface::decodeContentBatch(line,unhex))
                overlay->rememberMany(std::move(*results));
            continue;
        }
        // Content result: original and translated UTF-8 hex. Empty second
        // field means keep the original. Both fields are independently bounded.
        // Never attach a delayed reply to a different text just because an ID
        // was reused while the request was running.
        if(overlay&&line.starts_with("C\t")){
            if(line.size()<=32771){
                auto sep=line.find('\t',2);
                if(sep!=std::string::npos&&sep<=16386){
                    auto source=unhex(line.substr(2,sep-2));
                    auto encoded=line.substr(sep+1);
                    auto replacement=unhex(encoded);
                    if(!source.empty()&&(encoded.empty()||!replacement.empty()))
                        overlay->remember(std::move(source),std::move(replacement));
                }
            }
            continue;
        }
        if(overlay&&line.starts_with("O\t")&&line.size()<=24){
            try{size_t used=0;auto id=std::stoull(line.substr(2),&used);if(id&&used==line.size()-2)overlay->original(id);}catch(...){}
            continue;
        }
        if(!overlay||line.size()>16500||!line.starts_with("T\t"))continue;
        const auto sep=line.find('\t',2);if(sep==std::string::npos||sep>24)continue;
        try{
            size_t consumed=0;auto id=std::stoull(line.substr(2,sep-2),&consumed);
            if(!id||consumed!=sep-2)continue;
            overlay->translate(id,unhex(line.substr(sep+1)));
        }catch(...){}
    }
    if(overlay)overlay->clear();
    PostThreadMessageW(ownerThread,Stop,0,0);
}
int wmain(int argc,wchar_t** argv) {
    std::set<std::wstring> excluded;
    bool present=false,softwareOverlay=false,overlayProbe=false,overlayDebug=false;
    std::string initialExperience="-";
#ifdef ROOTS_SURFACE_OCR
    bool useOcr=true;
#else
    bool useOcr=false;
#endif
    for(int i=1;i<argc;++i){
        std::wstring a=lower(argv[i]);
        if(a==L"--experience-epoch"&&i+1<argc){
            std::wstring arg=argv[++i];initialExperience.assign(arg.begin(),arg.end());
            if(!validEpoch(initialExperience))return 2;
        }
        else if(a==L"--binary-pipe")binaryPipe=true; // legacy compatible no-op
        else if(a==L"--legacy-text-pipe")binaryPipe=false;
        else if(a==L"--present")present=true;
        else if(a==L"--software-overlay"){present=true;softwareOverlay=true;}
        else if(a==L"--overlay-probe"){present=true;overlayProbe=true;}
        else if(a==L"--overlay-debug"||a==L"--debug"){present=true;overlayDebug=true;}
        else if(a==L"--record-overlay")present=true; // legacy flag; overlay is always recordable
        else if(a==L"--ocr")useOcr=true;
        else if(a==L"--no-ocr")useOcr=false;
        else if(a==L"--exclude" && i+1<argc){
            std::wstring name=lower(argv[++i]);
            if(name.empty() || name.size()>128 || !name.ends_with(L".exe") ||
               name.find_first_of(L"\\/:*?")!=std::wstring::npos) return 2;
            excluded.insert(std::move(name));
        } else return 2;
    }
    // Refuse a direct terminal run; the approved receiver owns all textual output.
    DWORD consoleMode=0;if(GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE),&consoleMode))return 2;
    if(GetFileType(GetStdHandle(STD_OUTPUT_HANDLE))!=FILE_TYPE_PIPE ||
       GetFileType(GetStdHandle(STD_INPUT_HANDLE))!=FILE_TYPE_PIPE)return 2;
    if(binaryPipe&&(_setmode(_fileno(stdin),_O_BINARY)==-1||_setmode(_fileno(stdout),_O_BINARY)==-1))return 2;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if(FAILED(CoInitializeEx(nullptr,COINIT_MULTITHREADED)))return 3;
#ifdef ROOTS_SURFACE_OCR
    bool winrtReady=false;
    if(useOcr){
        winrtReady=SUCCEEDED(RoInitialize(RO_INIT_MULTITHREADED));
        if(!winrtReady){
            useOcr=false;
            std::cerr<<"Surface: WinRT initialization unavailable; using UI Automation.\n";
        }
    }
#endif
    ComPtr<IUIAutomation> automation;
    CoCreateInstance(CLSID_CUIAutomation,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&automation));
    if(!automation){std::cerr<<"Surface: UI Automation unavailable. No unsafe unredacted capture will be attempted.\\n";CoUninitialize();return 3;}
    ComPtr<IUIAutomation2> automation2;
    if(SUCCEEDED(automation.As(&automation2))){automation2->put_ConnectionTimeout(1500);automation2->put_TransactionTimeout(1500);}
#ifdef ROOTS_SURFACE_OCR
    std::unique_ptr<OcrLane> ocr;
    if(useOcr){try{ocr=std::make_unique<OcrLane>(present,overlayDebug,present?requestFastTick:nullptr,present?requestTick:nullptr);}catch(...){useOcr=false;std::cerr<<"Surface: OCR initialization failed; using UI Automation.\n";}}
#else
    if(useOcr)return 4;
#endif
    ownerThread=GetCurrentThreadId(); MSG msg{};
    PeekMessageW(&msg,nullptr,WM_USER,WM_USER,PM_NOREMOVE);
    WNDCLASSW wc{};wc.lpfnWndProc=signalProc;wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=L"RootsSurfaceSignals";
    if(!RegisterClassW(&wc))return 3;
    signalWindow=CreateWindowExW(0,wc.lpszClassName,L"",WS_POPUP,0,0,0,0,nullptr,nullptr,wc.hInstance,nullptr);
    if(!signalWindow||!WTSRegisterSessionNotification(signalWindow,NOTIFY_FOR_THIS_SESSION))return 3;
    auto hook=SetWinEventHook(EVENT_SYSTEM_FOREGROUND,EVENT_SYSTEM_FOREGROUND,nullptr,foreground,0,0,WINEVENT_OUTOFCONTEXT|WINEVENT_SKIPOWNPROCESS);
    if(!hook||!SetTimer(signalWindow,1,present?100:1000,nullptr))return 3;
    // One pipe carries serialized storage-policy and translation-result
    // commands. EOF still stops the owned native process.
    std::shared_ptr<RetainedOverlay> overlay;
    if(present)overlay=std::make_shared<RetainedOverlay>(softwareOverlay,overlayProbe);
    auto experience=std::make_shared<ExperienceEpoch>(initialExperience);
    std::thread([overlay,experience]{readControl(overlay,experience);}).detach();
    std::vector<OverlayElement> lastElements;
    uint64_t nextElement=0;
    auto clearPresentation=[&]{
        if(!overlay)return;
        overlay->clear();
        if(!lastElements.empty()){lastElements.clear();if(binaryPipe)std::cout<<wire::begin(0,0,0)<<wire::frame(wire::sceneEnd,{})<<std::flush;else std::cout<<"@begin\t0\t0\t0\n@end\n"<<std::flush;}
    };
    auto publishPresentation=[&](Target const& targetWindow,RECT windowBounds,std::vector<SurfaceText> const& rows,
            RECT captureBounds={},std::vector<SurfaceText> const* optical=nullptr,const char* captureStatus=""){
        if(!overlay)return;
        OverlayScene scene{targetWindow.hwnd,targetWindow.pid,windowBounds,{}};
        if(overlayDebug){
            scene.debug=true;scene.captureBounds=captureBounds;
            scene.captureStatus=std::wstring(captureStatus,captureStatus+std::strlen(captureStatus));
#ifdef ROOTS_SURFACE_OCR
            if(ocr){scene.feed=ocr->debugFeed();scene.debugEpoch=ocr->debugEpoch();}
#endif
            if(optical)for(auto const& row:*optical)if(row.trackingId){RECT b=row.bounds;OffsetRect(&b,captureBounds.left,captureBounds.top);
                scene.tracks.push_back({b,row.trackingId*2-1});}
        }
        std::unordered_set<uint64_t> reused;
        for(auto const& row:rows){
            if(scene.elements.size()>=256||!row.style.valid||ownDiagnosticText(row.text)||
               !roots::surface::translationCandidate(row.text,row.confidence,row.optical,row.detectorScore))continue;
            RECT ink{row.style.inkLeft,row.style.inkTop,row.style.inkRight,row.style.inkBottom};
            if(IsRectEmpty(&ink))continue;
            // Use the actual printed glyph area, not the enclosing button,
            // document or paragraph. Leave room for antialiasing inside the
            // verified capture rectangle, without covering adjacent controls.
            const LONG pad=std::clamp<LONG>((ink.bottom-ink.top)/12,1,3);
            InflateRect(&ink,pad,pad);
            RECT box{},clip{};
            if(!IntersectRect(&box,&ink,&row.bounds)||
               !IntersectRect(&clip,&box,&windowBounds)||!EqualRect(&clip,&box))continue;
            if(box.left< -32768||box.top< -32768||box.left>32768||box.top>32768||
               box.right-box.left>8192||box.bottom-box.top>8192||utf8(row.text).empty())continue;
            const LONG fitRight=std::clamp<LONG>(row.style.fitRight,box.right,windowBounds.right);
            OverlayElement e{0,box,row.style.font16,row.style.foreground,row.style.background,row.text,fitRight};
            auto nearColor=[](uint32_t a,uint32_t b){
                for(unsigned shift:{0u,8u,16u})
                    if(std::abs(int((a>>shift)&255u)-int((b>>shift)&255u))>12)return false;
                return true;
            };
            const auto key=exactTextKey(e.original);
            const OverlayElement* best=nullptr;double bestScore=0;
            auto area=[](RECT const& r){return double(r.right-r.left)*(r.bottom-r.top);};
            const auto h=e.bounds.bottom-e.bounds.top;
            for(auto const& prior:lastElements){
                if(row.trackingId||prior.id%2||reused.contains(prior.id)||exactTextKey(prior.original)!=key)continue;
                RECT overlap{};
                const double smaller=std::min(area(prior.bounds),area(e.bounds));
                double overlapRatio=0;
                if(smaller>0&&IntersectRect(&overlap,&prior.bounds,&e.bounds))
                    overlapRatio=area(overlap)/smaller;
                const LONG tolerance=std::clamp<LONG>(h/5,3,8);
                const bool nearBounds=std::abs(prior.bounds.left-e.bounds.left)<=tolerance&&
                    std::abs(prior.bounds.top-e.bounds.top)<=tolerance&&
                    std::abs(prior.bounds.right-e.bounds.right)<=tolerance&&
                    std::abs(prior.bounds.bottom-e.bounds.bottom)<=tolerance;
                if(!nearBounds&&overlapRatio<0.65)continue;
                const double score=overlapRatio+(nearBounds?1.0:0.0);
                if(score>bestScore){best=&prior;bestScore=score;}
            }
            if(best){
                e.id=best->id;e.original=best->original;
                if(std::abs(int(best->font16)-int(e.font16))<=16&&
                   nearColor(best->foreground,e.foreground)&&nearColor(best->background,e.background)&&
                   std::abs(best->bounds.left-e.bounds.left)<=2&&std::abs(best->bounds.top-e.bounds.top)<=2&&
                   std::abs(best->bounds.right-e.bounds.right)<=2&&std::abs(best->bounds.bottom-e.bounds.bottom)<=2&&
                   std::abs(best->layoutRight-e.layoutRight)<=2)e=*best;
            }
            // Optical tracking IDs are never recycled. Odd/even namespaces
            // prevent collisions with semantic elements and delayed replies.
            if(row.trackingId)e.id=row.trackingId*2-1;
            else if(!e.id)e.id=++nextElement*2;
            reused.insert(e.id);scene.elements.push_back(std::move(e));
        }
        std::sort(scene.elements.begin(),scene.elements.end(),[](auto const& a,auto const& b){return a.id<b.id;});
        bool changed=scene.elements.size()!=lastElements.size();
        if(!changed)for(size_t i=0;i<lastElements.size();++i)
            if(lastElements[i].id!=scene.elements[i].id||lastElements[i].original!=scene.elements[i].original){changed=true;break;}
        // Geometry and style are native-only changes. Send the managed
        // translation client a snapshot only when content membership changes.
        // The compositor already coalesces revisions in a latest-only mailbox.
        if(changed){
            std::ostringstream out;
            if(binaryPipe){
                out<<wire::begin(targetWindow.pid,targetWindow.created,reinterpret_cast<uintptr_t>(targetWindow.hwnd));
                for(auto const& e:scene.elements)out<<wire::item(e.id,e.bounds.left,e.bounds.top,
                    e.bounds.right-e.bounds.left,e.bounds.bottom-e.bounds.top,e.font16,e.foreground,e.background,utf8(e.original));
                out<<wire::frame(wire::sceneEnd,{});
            }else{
                out<<"@begin\t"<<targetWindow.pid<<'\t'<<targetWindow.created<<'\t'
                    <<reinterpret_cast<uintptr_t>(targetWindow.hwnd)<<'\n';
                for(auto const& e:scene.elements)out<<"@item\t"<<e.id<<'\t'<<e.bounds.left<<'\t'<<e.bounds.top
                    <<'\t'<<e.bounds.right-e.bounds.left<<'\t'<<e.bounds.bottom-e.bounds.top<<'\t'<<e.font16
                    <<'\t'<<e.foreground<<'\t'<<e.background<<'\t'<<hex(e.original)<<'\n';
                out<<"@end\n";
            }
            // Publish native membership before a very fast cached reply can arrive.
            lastElements=scene.elements;overlay->publish(std::move(scene));
            std::cout<<out.str()<<std::flush;
        }else {lastElements=scene.elements;overlay->publish(std::move(scene));} // native transforms only
    };
    Target current;unsigned long long session=0;
    auto previous=Clock::now(), spanStart=previous;long long startUtc=utc(),lastUtc=startUtc;
    bool wasIdle=false;std::vector<SurfaceText> seenUia,seenOcr;
    std::string appliedExperience;
    bool needFreshExperienceOcr=true;
    auto lastReport=Clock::time_point{};
    unsigned long long textUia=0,textOcr=0;
    auto close=[&](Clock::time_point end,long long endUtc){
        if(!appliedExperience.empty()&&appliedExperience!="-"&&current.hwnd&&end>spanStart&&endUtc>=startUtc)
            emit(wasIdle?"idle":"focused",session,current,startUtc,endUtc,spanStart,end,{},L"Foreground activity");
        spanStart=end;startUtc=endUtc;
    };
    requestTick();
    while(GetMessageW(&msg,nullptr,0,0)>0) {
        if(msg.message==Stop){clearPresentation();close(previous,lastUtc);break;}
        if(msg.message!=Tick){TranslateMessage(&msg);DispatchMessageW(&msg);continue;}
        // Consume the coalesced notification. A frame arriving during this
        // pass may request one more pass, never an unbounded queue.
        tickQueued.store(false,std::memory_order_release);
        auto now=Clock::now();auto wall=utc();auto next=target(excluded);bool isIdle=idle();
        const auto requestedExperience=experience->read();
        if(requestedExperience!=appliedExperience){
            appliedExperience=requestedExperience;
            // No interval or deduplication state crosses a storage boundary.
            // Do NOT clear the retained scene, restart OCR, or reset the
            // translation connection merely because recording was toggled.
            seenUia.clear();seenOcr.clear();needFreshExperienceOcr=true;
            spanStart=now;startUtc=wall;
            if(binaryPipe)std::cout<<wire::frame(wire::epoch,wire::epochCore(appliedExperience))<<std::flush;
            else std::cout<<"@experience\t"<<appliedExperience<<'\n'<<std::flush;
        }
        const bool recording=appliedExperience!="-";
        const auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(now-previous).count();
        const bool gap=elapsed>3000||wall<lastUtc||std::llabs((wall-lastUtc)-elapsed)>3000;
        if(!(next==current)||isIdle!=wasIdle) {
            const bool sourceChanged=!(next==current);
            if(sourceChanged)clearPresentation();
            close(previous,lastUtc);current=next;++session;spanStart=now;startUtc=wall;wasIdle=isIdle;lastReport={};
            if(sourceChanged){seenUia.clear();seenOcr.clear();
#ifdef ROOTS_SURFACE_OCR
                if(ocr)ocr->reset();
#endif
            }
        }
        if(gap){close(previous,lastUtc);spanStart=now;startUtc=wall;}
        if(current.hwnd && now-spanStart>=std::chrono::seconds(5))close(now,wall);
        previous=now;lastUtc=wall;
        // Idle is an activity label, not a reason to stop observing an unlocked screen.
        if(!current.hwnd){clearPresentation();continue;}
        auto scan=uia(automation.Get(),current.hwnd);
        if(scan.ownView||!(target(excluded)==current)){
            clearPresentation();seenUia.clear();seenOcr.clear();
#ifdef ROOTS_SURFACE_OCR
            if(ocr)ocr->reset();
#endif
            continue;
        }
        if(recording)for(const auto& row:scan.rows){
            if(std::none_of(seenUia.begin(),seenUia.end(),[&](const auto& prior){return sameTextAt(prior,row);}))
                {emit("uia",session,current,wall,wall,now,now,row.bounds,row.text);++textUia;}
        }
        // Keep the original scan for cross-lane deduplication. UIA has already
        // been committed if a game cutscene or window change interrupts OCR.
        if(recording&&scan.complete)seenUia=scan.rows;
        else if(recording) {
            for(const auto& row:scan.rows)
                if(std::none_of(seenUia.begin(),seenUia.end(),[&](const auto& prior){return sameTextAt(prior,row);}))
                    seenUia.push_back(row);
            if(seenUia.size()>512)seenUia.erase(seenUia.begin(),seenUia.begin()+(seenUia.size()-512));
        }
        std::vector<SurfaceText> optical;RECT captureDesktop{};bool opticalReady=false;
        // A complete *safety* query is enough for OCR. The structured text
        // query may be partial, and ordinary editable controls only mask their
        // own screen rectangles. Pixels are redacted before recognition.
        const char* opticalState=useOcr?"safety-query-unavailable":"disabled";
#ifdef ROOTS_SURFACE_OCR
        RECT currentBounds{};
        if(ocr&&scan.maskReady&&!scan.ownView&&target(excluded)==current&&
           GetWindowRect(current.hwnd,&currentBounds)&&EqualRect(&currentBounds,&scan.inspectedBounds)){
            opticalReady=ocr->read(current.hwnd,optical,captureDesktop,scan.masks,overlay?&scan.rows:nullptr);
            opticalState=ocr->status();
        } else if(ocr){ocr->reset();seenOcr.clear();}
#endif
        if(!(target(excluded)==current)){
            clearPresentation();seenOcr.clear();
#ifdef ROOTS_SURFACE_OCR
            if(ocr)ocr->reset();
#endif
            continue;
        }
        // Quiet-retained OCR belongs to the earlier reading pass. After a
        // resume, wait for verified fresh pixels before retaining it again.
        if(opticalReady&&std::string(opticalState)!="quiet-retained")needFreshExperienceOcr=false;
        if(recording&&opticalReady&&!needFreshExperienceOcr){
            std::vector<SurfaceText> unique;
            for(const auto& row:optical){
                SurfaceText mapped=row;
                const bool known=captureDesktop.right>captureDesktop.left&&captureDesktop.bottom>captureDesktop.top;
                if(known)OffsetRect(&mapped.bounds,captureDesktop.left,captureDesktop.top);
                if(known&&std::any_of(scan.rows.begin(),scan.rows.end(),[&](const auto& semantic){return sameTextAt(semantic,mapped);}))continue;
                if(std::none_of(seenOcr.begin(),seenOcr.end(),[&](const auto& prior){return sameTextAt(prior,row);}))
                    {emit("ocr",session,current,wall,wall,now,now,row.bounds,row.text);++textOcr;}
                unique.push_back(row);
            }
            seenOcr=std::move(unique);
        }
        if(overlay){
            RECT sourceBounds{};
            if(opticalReady&&!IsRectEmpty(&captureDesktop)&&GetWindowRect(current.hwnd,&sourceBounds)&&
               EqualRect(&sourceBounds,&scan.inspectedBounds)&&target(excluded)==current){
                std::vector<SurfaceText> renderRows;
                for(auto row:optical){
                    OffsetRect(&row.bounds,captureDesktop.left,captureDesktop.top);
                    if(row.style.valid){
                        row.style.inkLeft+=captureDesktop.left;row.style.inkRight+=captureDesktop.left;
                        row.style.inkTop+=captureDesktop.top;row.style.inkBottom+=captureDesktop.top;
                        row.style.fitRight+=captureDesktop.left;
                        renderRows.push_back(std::move(row));
                    }
                }
                // OCR line geometry is more specific than a UIA button or
                // paragraph rectangle. Never cover it with a duplicate mask.
                for(auto const& row:scan.rows){
                    if(!row.style.valid)continue;
                    if(std::none_of(renderRows.begin(),renderRows.end(),[&](auto const& r){
                        RECT overlap{};return IntersectRect(&overlap,&r.bounds,&row.bounds)!=FALSE;
                    }))renderRows.push_back(row);
                }
                publishPresentation(current,sourceBounds,renderRows,captureDesktop,&optical,opticalState);
            }else if(overlayDebug&&scan.maskReady&&!scan.ownView&&target(excluded)==current&&
                GetWindowRect(current.hwnd,&sourceBounds)&&EqualRect(&sourceBounds,&scan.inspectedBounds)){
                // Display actual capture status while waiting for a readable
                // frame. No stale detection coordinates are projected here.
                publishPresentation(current,sourceBounds,{}, {},nullptr,opticalState);
            }else if(std::string(opticalState)!="waiting-for-fresh-frame"){
                clearPresentation();
                // Explicit probe needs no captured text. Keep it tied to the
                // verified foreground source and never enable it by default.
                if(overlayProbe&&!scan.ownView&&target(excluded)==current&&
                   GetWindowRect(current.hwnd,&sourceBounds)&&!IsRectEmpty(&sourceBounds))
                    overlay->publish({current.hwnd,current.pid,sourceBounds,{}});
            }
            // A transient absence of a fresh frame does not redraw or clear a
            // stable scene. The render thread independently hides expired or
            // invalid geometry, so a stalled capture never leaves it forever.
        }
        if(lastReport==Clock::time_point{}||now-lastReport>=std::chrono::seconds(5)){
            lastReport=now;
            // Counts and state only, never captured text.
            const auto cjk=std::count_if(optical.begin(),optical.end(),[](const auto& row){
                return std::any_of(row.text.begin(),row.text.end(),[](wchar_t ch){
                    return (ch>=0x3040&&ch<=0x30ff)||(ch>=0x3400&&ch<=0x9fff);
                });
            });
            const auto styled=std::count_if(optical.begin(),optical.end(),[](const auto& row){return row.style.valid;});
            std::ostringstream diagnostic;
            diagnostic<<"Surface: process "<<current.pid<<"; UIA "<<scan.rows.size()<<" visible, "<<(scan.complete?"complete":"partial")
                <<"; masks "<<scan.masks.size()<<"; largest mask "<<std::lround(scan.largestMaskPercent)
                <<"% type "<<scan.largestMaskType<<" password "<<(scan.largestMaskPassword?1:0)
                <<"; OCR "<<opticalState<<" ("<<optical.size()<<" lines, "<<cjk<<" CJK, "<<styled<<" styled)"
                <<"; overlay "<<lastElements.size()<<" live elements; Experience "<<(recording?"on":"off")
                <<"; totals UIA "<<textUia<<", OCR "<<textOcr<<'\n';
            std::cerr<<diagnostic.str();
        }

    }
#ifdef ROOTS_SURFACE_OCR
    ocr.reset();
#endif
    if(overlay)overlay->clear();
    KillTimer(signalWindow,1);UnhookWinEvent(hook);
    WTSUnRegisterSessionNotification(signalWindow);DestroyWindow(signalWindow);
    automation2.Reset();automation.Reset();
#ifdef ROOTS_SURFACE_OCR
    if(winrtReady)RoUninitialize();
#endif
    CoUninitialize();return 0;
}

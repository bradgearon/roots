// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
package com.wds.sixstars.contextoverlay;

import java.io.IOException;
import java.nio.*;
import java.nio.charset.*;
import java.util.*;

/** Same RBIN v1 profile as DesktopBinaryKnowledge. No struct casts, JSON or
 * hex strings on the wire; preserve the existing semantic ID/hash domains. */
final class BinaryKnowledge {
    static final int MANIFEST=0x0302,ARCHIVE=0x0303,HEADER=20,ROW=84,MANIFEST_BYTES=20+64*36;
    private BinaryKnowledge(){}
    static ByteBuffer allocate(int type,int size)throws IOException{
        if(size<0||size>KnowledgeChunk.MAX_RAW-HEADER)throw new IOException("Binary frame size");
        ByteBuffer b=ByteBuffer.allocate(HEADER+size).order(ByteOrder.LITTLE_ENDIAN);
        b.put(new byte[]{'R','B','I','N'}).putShort((short)1).putShort((short)type)
            .putShort((short)1).putShort((short)0).putInt(size).putInt(size);
        return b;
    }
    static ByteBuffer read(byte[] frame,int type)throws IOException{
        if(frame.length<HEADER||frame.length>KnowledgeChunk.MAX_RAW)throw new IOException("Binary frame length");
        ByteBuffer b=ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN);
        if(b.get()!='R'||b.get()!='B'||b.get()!='I'||b.get()!='N'||b.getShort()!=1||
            Short.toUnsignedInt(b.getShort())!=type||b.getShort()!=1||b.getShort()!=0||
            b.getInt()!=frame.length-HEADER)throw new IOException("Binary frame profile");
        int size=b.getInt();
        if(size<0||size>b.remaining())throw new IOException("Binary core bounds");
        ByteBuffer core=b.slice().order(ByteOrder.LITTLE_ENDIAN);core.limit(size);
        b.position(HEADER+size);
        int previous=0;
        while(b.hasRemaining()){
            if(b.remaining()<8)throw new IOException("Truncated binary extension");
            int tag=Short.toUnsignedInt(b.getShort()),flags=Short.toUnsignedInt(b.getShort()),n=b.getInt();
            if(tag<=previous||flags!=0||n<0||n>b.remaining())throw new IOException("Invalid binary extension");
            b.position(b.position()+n);previous=tag;
        }
        return core;
    }
    static byte[] hash(String value)throws IOException{
        if(!EncounterBindings.digest(value))throw new IOException("Invalid hash");
        byte[] bytes=new byte[32];
        for(int i=0;i<32;i++)bytes[i]=(byte)Integer.parseInt(value.substring(2*i,2*i+2),16);
        return bytes;
    }
    static byte[] bytes(ByteBuffer b,int n)throws IOException{
        if(n<0||n>b.remaining())throw new IOException("Truncated binary field");
        byte[] value=new byte[n];b.get(value);return value;
    }
    static byte[] utf8(String value)throws CharacterCodingException{
        ByteBuffer b=StandardCharsets.UTF_8.newEncoder().onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT).encode(CharBuffer.wrap(value));
        byte[] result=new byte[b.remaining()];b.get(result);return result;
    }
    static String text(byte[] data)throws CharacterCodingException{
        return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(data)).toString();
    }
    static byte[] manifest(KnowledgeManifest manifest)throws Exception{
        ByteBuffer b=allocate(MANIFEST,64*36);
        for(int i=0;i<64;i++){
            var p=manifest.part(i);b.put(hash(p.root())).putInt(p.count());
        }
        return b.array();
    }
    static List<KnowledgeManifest.Part> readManifest(byte[] frame)throws Exception{
        ByteBuffer b=read(frame,MANIFEST);
        if(b.remaining()!=64*36)throw new IOException("Binary manifest size");
        List<KnowledgeManifest.Part> result=new ArrayList<>();long total=0;
        String empty=KnowledgeChunk.hash(new byte[0]);
        for(int i=0;i<64;i++){
            String root=MeshItem.hex(bytes(b,32));int count=b.getInt();
            if(count<0||(total+=count)>4000000||count==0&&!root.equals(empty))throw new IOException("Manifest partition");
            result.add(new KnowledgeManifest.Part(root,count));
        }
        return result;
    }
    static byte[] row(MeshItem item)throws Exception{
        MeshItem.Graph g=item.graph();
        String[] fields=g==null?new String[]{item.language(),item.topic(),item.text(),item.link()}:
            new String[]{g.source(),g.key(),g.language(),item.text()};
        byte[][] values=new byte[4][];int size=ROW;
        for(int i=0;i<4;i++){
            values[i]=utf8(fields[i]);if(values[i].length>16384)throw new IOException("Knowledge field too long");
            size+=values[i].length;
        }
        ByteBuffer b=ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        b.put((byte)(g==null?0:g.kind().equals("fragment")?1:2)).put((byte)0);
        for(byte[] value:values)b.putShort((short)value.length);
        b.putShort((short)0).put(hash(item.id())).put(g==null?new byte[32]:hash(item.payloadDigest()))
            .putLong(g==null?0:g.at());
        for(byte[] value:values)b.put(value);
        return b.array();
    }
    static MeshItem readRow(ByteBuffer b)throws Exception{
        if(b.remaining()<ROW)throw new IOException("Knowledge row header");
        int kind=Byte.toUnsignedInt(b.get());if(kind>2||b.get()!=0)throw new IOException("Knowledge type");
        int[] lengths=new int[4];
        for(int i=0;i<4;i++){lengths[i]=Short.toUnsignedInt(b.getShort());if(lengths[i]>16384)throw new IOException("Knowledge field length");}
        if(b.getShort()!=0)throw new IOException("Reserved row bits");
        String id=MeshItem.hex(bytes(b,32));byte[] digest=bytes(b,32);long at=b.getLong();
        String[] f=new String[4];for(int i=0;i<4;i++)f[i]=text(bytes(b,lengths[i]));
        if(b.hasRemaining())throw new IOException("Trailing knowledge bytes");
        MeshItem result;
        if(kind==0){
            if(at!=0||!Arrays.equals(digest,new byte[32]))throw new IOException("Legacy provenance");
            result=MeshItem.create(f[0],f[1],f[2],f[3]);
            if(!result.language().equals(f[0])||!result.topic().equals(f[1])||!result.text().equals(f[2])||!result.link().equals(f[3]))
                throw new IOException("Noncanonical legacy publication");
        }else{
            result=MeshItem.graphItem(new MeshItem.Graph(kind==1?"fragment":"branch",f[0],f[1],f[2],at),f[3]);
            if(!result.payloadDigest().equals(MeshItem.hex(digest)))throw new IOException("Graph provenance mismatch");
        }
        if(!result.id().equals(id))throw new IOException("Knowledge ID mismatch");
        return result;
    }
    static byte[] archive(List<byte[]> rows,int count)throws Exception{
        if(count<1||count>rows.size()||count>KnowledgeChunk.MAX_ITEMS)throw new IOException("Archive count");
        int size=4;for(int i=0;i<count;i++)size=Math.addExact(size,4+rows.get(i).length);
        ByteBuffer b=allocate(ARCHIVE,size);b.putInt(count);
        for(int i=0;i<count;i++){byte[] row=rows.get(i);b.putInt(row.length).put(row);}
        return b.array();
    }
    static List<MeshItem> readArchive(byte[] frame,List<String> requested,int count)throws Exception{
        ByteBuffer b=read(frame,ARCHIVE);
        if(b.remaining()<4||count<1||count>requested.size()||count>KnowledgeChunk.MAX_ITEMS||b.getInt()!=count)
            throw new IOException("Binary archive count");
        List<MeshItem> result=new ArrayList<>(count);
        for(int i=0;i<count;i++){
            if(b.remaining()<4)throw new IOException("Truncated row");
            int n=b.getInt();if(n<ROW||n>b.remaining())throw new IOException("Binary row bounds");
            ByteBuffer row=b.slice().order(ByteOrder.LITTLE_ENDIAN);row.limit(n);b.position(b.position()+n);
            MeshItem item=readRow(row);
            if(!item.id().equals(requested.get(i)))throw new IOException("Unexpected archive member");
            result.add(item);
        }
        if(b.hasRemaining())throw new IOException("Trailing archive bytes");
        return result;
    }
}

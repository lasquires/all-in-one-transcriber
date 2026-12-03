package main
import (
 "archive/zip"
 "encoding/binary"
 "encoding/hex"
 "fmt"
 "io"
 "os"
 "os/exec"
 "path/filepath"
 "strings"
)
func run() error {
 exe,e:=os.Executable(); if e!=nil{return e}
 f,e:=os.Open(exe); if e!=nil{return e}; defer f.Close()
 st,e:=f.Stat(); if e!=nil{return e}
 if st.Size()<48{return fmt.Errorf("missing embedded runtime")}
 t:=make([]byte,48); if _,e=f.ReadAt(t,st.Size()-48);e!=nil{return e}
 n:=int64(binary.LittleEndian.Uint64(t[:8]))
 if string(t[40:])!="AIOSTT01"||n<=0||n>st.Size()-48{return fmt.Errorf("invalid runtime")}
 cache,e:=os.UserCacheDir(); if e!=nil{return e}
 root:=filepath.Join(cache,"AllInOneTranscriber","runtime")
 if e=os.MkdirAll(root,0755);e!=nil{return e}
 dest:=filepath.Join(root,hex.EncodeToString(t[8:40]))
 ready:=filepath.Join(dest,".ready")
 if _,e=os.Stat(ready);e!=nil{
  fmt.Println("Preparing bundled runtime (first launch only)...")
  tmp,e:=os.MkdirTemp(root,"extract-");if e!=nil{return e};defer os.RemoveAll(tmp)
  z,e:=zip.NewReader(io.NewSectionReader(f,st.Size()-48-n,n),n);if e!=nil{return e}
  for _,a:=range z.File{
   rel:=filepath.FromSlash(a.Name)
   if !filepath.IsLocal(rel)||a.Mode()&os.ModeSymlink!=0{return fmt.Errorf("unsafe archive path")}
   p:=filepath.Join(tmp,rel)
   if a.FileInfo().IsDir(){if e=os.MkdirAll(p,0755);e!=nil{return e};continue}
   if e=os.MkdirAll(filepath.Dir(p),0755);e!=nil{return e}
   if e=extract(a,p);e!=nil{return e}
  }
  if e=os.WriteFile(filepath.Join(tmp,".ready"),[]byte("ok"),0644);e!=nil{return e}
  if e=os.Rename(tmp,dest);e!=nil{if _,x:=os.Stat(ready);x!=nil{return e}}
 }
 args:=append([]string{filepath.Join(dest,"launch.py")},os.Args[1:]...)
 cmd:=exec.Command(filepath.Join(dest,"python.exe"),args...)
 cmd.Dir=dest;cmd.Stdin=os.Stdin;cmd.Stdout=os.Stdout;cmd.Stderr=os.Stderr
 paths:=[]string{dest,filepath.Join(dest,"DLLs"),filepath.Join(dest,"Lib","site-packages","torch","lib"),os.Getenv("PATH")}
 cmd.Env=append(os.Environ(),"PATH="+strings.Join(paths,string(os.PathListSeparator)),"PYTHONNOUSERSITE=1")
 return cmd.Run()
}
func extract(a *zip.File,p string)error{
 r,e:=a.Open();if e!=nil{return e};defer r.Close()
 w,e:=os.OpenFile(p,os.O_WRONLY|os.O_CREATE|os.O_EXCL,0644);if e!=nil{return e}
 _,e=io.Copy(w,r);c:=w.Close();if e!=nil{return e};return c
}
func main(){if e:=run();e!=nil{fmt.Fprintln(os.Stderr,"Transcriber:",e);if len(os.Args)==1{fmt.Println("Press Enter to close.");fmt.Scanln()};os.Exit(1)}}

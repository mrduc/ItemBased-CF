from pathlib import Path
import urllib.request
import urllib.error
import zipfile 


def main():
    currentFile=Path(__file__).resolve()
 
    root=currentFile.parents[2]
    #creating the data/raw folders

    print(root)
    Path(f"{root}/data/raw").mkdir(parents=True, exist_ok=True)


    #downloading the data from link
    URL="https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    
    zippath=f"{root}/data/raw/ml-1m.zip"
    try:
        print("downloading")
        urllib.request.urlretrieve(URL,zippath)

    except urllib.error.URLError as error:
        print(f"Error : {error}")
        return 
    except OSError as OE :
        print(f"can't save zip file : {OE}")
        return


    #unzip the datasets 
    
    print("unzipping:")
    try:
        with zipfile.ZipFile(zippath,"r") as zipe:
            zipe.extractall(f"{root}/data/raw")
            print("Completed")

    except zipfile.BadZipFile:
        print("Error: The downloaded file is corrupted or not a valid zip archive.")
        return
    except OSError as error:
        print(f"Extraction error: {error}")
        return
 
if (__name__=="__main__"):
    main()


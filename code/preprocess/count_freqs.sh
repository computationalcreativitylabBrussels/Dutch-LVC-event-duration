#!/bin/bash
############################################################
# Help                                                     #
############################################################
Help()
{
   # Display Help
   echo "Generate a file with the frequencies of each lemma in the given corpus."
   echo
   echo "Syntax: count_freqs.sh input output"
   echo "input     Path to input file."
   echo "input format: preprocessed corpus existing of word_pos tokens separated by spaces"
   echo "output    Path to output file."
   echo "output format: line_number,count,lemma_pos"
   echo
}

############################################################
############################################################
# Main program                                             #
############################################################
############################################################
last=${@:$#} # last parameter

echo $last

other=${*%${!#}} # all parameters except the last



cat $other | ggrep -oP  '\K(\S+)(?=\s)' | sort | uniq -c | sort -k1 -n -r | awk '{a[$2] += $1} END{for (i in a) print a[i], i}' | sort -k1 -n -r | nl | gsed -e 's/[[:space:]]\{1,\}/|/g' | gsed -e 's/^|//g' > $last

# source Dutch_LVC_FVC_pairs/.env &&  Dutch_LVC_FVC_pairs/code/preprocess/count_freqs.sh ${TEST_PATH}/test-data/cgn-2sen.tag.txt ${TEST_PATH}/preprocess/cgn-2sen_freqs.txt


